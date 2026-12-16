/**
 * Pure JSON Schema transforms for structured output and tools, and the check of a schema another
 * program wrote for a tool (`toolSchemaFault`).
 *
 * Each function reads a schema as `typeToSchema` emits it (or one written by hand) and returns
 * what a route sends: whether the schema has an open part, fits OpenAI's strict mode or stays within
 * Anthropic's grammar limits, the forced tool LangChain builds from it, or the schema rewritten for
 * what a provider takes. `planStructured` reads the open part and the limits to pick a structured
 * call's route, and the Responses adapter sends a tool whose `strict` is unset with `strict: false`
 * when its schema doesn't fit strict mode. None changes its input. Ints in a schema are `bigint`s and
 * floats numbers, so numbers are compared as JSON values, never across kinds.
 * Some transforms are ported from the provider SDKs and langchain-core; each such function names
 * its source.
 */

import { YianTypeError } from "../typesys/errors.ts";
import { type JsonObject, type JsonValue, logJson } from "../typesys/json.ts";
import { encodeBody } from "./body.ts";
import { copyJson, isPlainObject, put, ToolSpec } from "./messages.ts";

/**
 * Return whether a JSON schema has an open part: an empty `{}` subschema (any value), or an
 * `additionalProperties` that is `true` or a schema, anywhere, `$defs` included. An object with no
 * `additionalProperties` key is closed.
 *
 * These are the shapes `typeToSchema` emits for an `object`, a dict, `Any` or an elementless-list
 * output or tool argument; strict structured-output modes reject them, or close a dict to `{}`.
 * `planStructured` reads it to choose a non-strict route. Only the root and the subschemas under
 * `items`, the `properties` and `$defs` maps, and the `anyOf`, `oneOf` and `allOf` lists are read;
 * other keywords (`prefixItems`, `not`, `patternProperties`, `definitions`) are not. So an open schema
 * written another way, such as `{type: "object"}` or a `{title}`-only subschema, reads as closed.
 *
 * @param schema The JSON schema; it is only read.
 * @returns `true` when it has an open part; `false` when it has none or is not an object.
 */
export function hasOpenSchema(schema: JsonValue): boolean {
  return someSchema(schema, isOpen);
}

/**
 * Return whether OpenAI's strict mode can take a JSON schema and leave its meaning: it has no open
 * part, and no object in it has a property that its `required` leaves out. Strict mode requires every
 * property, so a model couldn't leave such a one out. A property that accepts null and defaults to it,
 * as an optional field of a record does (`typeToSchema`), counts as required: null says the same. It
 * reads the subschemas `hasOpenSchema` reads.
 *
 * The Responses API tries strict mode for a tool whose `strict` is unset, so the adapter sends any
 * other tool with `strict: false`.
 *
 * @param schema The JSON schema; it is only read.
 */
export function fitsStrictMode(schema: JsonValue): boolean {
  return !someSchema(schema, (node) => isOpen(node) || hasOptionalProperty(node));
}

/** Return whether `node` itself is open, as `hasOpenSchema` says. */
function isOpen(node: JsonObject): boolean {
  const extra = node["additionalProperties"];
  return Object.keys(node).length === 0 || extra === true || isPlainObject(extra);
}

/** Return whether `node` has a property its `required` leaves out, other than one that defaults to null. */
function hasOptionalProperty(node: JsonObject): boolean {
  const { properties, required } = node;
  if (!isPlainObject(properties)) return false;
  const listed = new Set(Array.isArray(required) ? required : []);
  return Object.keys(properties).some((name) => !listed.has(name) && !defaultsToNull(properties[name]!));
}

/** Return whether `schema` has null as its default and among its `anyOf`. */
function defaultsToNull(schema: JsonValue): boolean {
  if (!isPlainObject(schema) || schema["default"] !== null) return false;
  const arms = schema["anyOf"];
  return Array.isArray(arms) && arms.some((arm) => isPlainObject(arm) && arm["type"] === "null");
}

/** Return whether `test` holds for `schema` or a subschema `hasOpenSchema` reads. */
function someSchema(schema: JsonValue, test: (node: JsonObject) => boolean): boolean {
  const stack: JsonValue[] = [schema];
  while (stack.length > 0) {
    const node = stack.pop()!;
    if (!isPlainObject(node)) continue;
    if (test(node)) return true;
    if (isPlainObject(node["items"])) stack.push(node["items"]);
    // Walk the maps by value, so an empty `properties: {}` is not itself open.
    for (const key of ["properties", "$defs"]) {
      const value = node[key];
      if (isPlainObject(value)) stack.push(...Object.values(value));
    }
    for (const key of ["anyOf", "oneOf", "allOf"]) {
      const value = node[key];
      if (Array.isArray(value)) stack.push(...value);
    }
  }
  return false;
}

/**
 * Return the function tool LangChain's `convert_to_openai_tool` builds from a JSON schema.
 *
 * Every `$ref` is inlined (`$defs` values are copied, not walked), the root's `$defs` and
 * `definitions` are dropped, the root's `title` names the tool and its `description` describes it
 * (`""` when absent), and every `title` keyword is removed except a property named `title`. Like
 * LangChain, title removal walks objects only, so a title inside an `anyOf`, `oneOf`, `allOf` or
 * `prefixItems` member is kept. Ported from langchain-core's `utils/function_calling.py`
 * (`_convert_json_schema_to_openai_function`, `_rm_titles`) and `utils/json_schema.py`
 * (`dereference_refs`) (see NOTICE).
 *
 * @param schema The JSON schema; it is not changed.
 * @param strict The tool's `strict` flag, passed through.
 * @returns The tool.
 * @throws {TypeError} For a `$ref` that is not a `#` fragment, or one that names nothing in the schema.
 */
export function functionTool(schema: JsonObject, strict: boolean | null): ToolSpec {
  // `dereference` builds a new tree, so the deletes below never reach `schema`.
  const parameters = dereference(schema, schema, new Set()) as JsonObject;
  delete parameters["definitions"];
  delete parameters["$defs"];
  const name = parameters["title"] ?? "";
  delete parameters["title"];
  const description = parameters["description"] ?? "";
  delete parameters["description"];
  return new ToolSpec({
    name: name as string,
    description: description as string,
    parameters: removeTitles(parameters, ""),
    strict,
  });
}

/**
 * Return a copy of `value` with every `$ref` object replaced by its resolved definition, the
 * object's other keys merged over it. A ref already being resolved on the current path (a
 * cycle) gives only those other keys. A `$defs` value is copied as is.
 */
function dereference(value: JsonValue, root: JsonObject, active: Set<JsonValue>): JsonValue {
  if (Array.isArray(value)) return value.map((item) => dereference(item, root, active));
  if (!isPlainObject(value)) return value;
  if (!Object.hasOwn(value, "$ref")) return dereferenceMembers(value, root, active);
  const ref = value["$ref"]!;
  const siblings: JsonObject = {};
  for (const key of Object.keys(value)) if (key !== "$ref") put(siblings, key, value[key]!);
  if (active.has(ref)) return dereferenceMembers(siblings, root, active);
  active.add(ref);
  const resolved = dereference(resolveRef(ref, root), root, active);
  active.delete(ref);
  if (Object.keys(siblings).length === 0) return resolved;
  const merged: JsonObject = {};
  if (isPlainObject(resolved)) for (const key of Object.keys(resolved)) put(merged, key, resolved[key]!);
  const extra = dereferenceMembers(siblings, root, active);
  for (const key of Object.keys(extra)) put(merged, key, extra[key]!);
  return merged;
}

/** Return a copy of `object` with each member dereferenced, except `$defs`, which is copied as is. */
function dereferenceMembers(object: JsonObject, root: JsonObject, active: Set<JsonValue>): JsonObject {
  const result: JsonObject = {};
  for (const key of Object.keys(object)) {
    const value = object[key]!;
    put(result, key, key === "$defs" ? copyJson(value) : dereference(value, root, active));
  }
  return result;
}

/** Return what a `#/a/b` ref names in `root`; a digit component indexes an array. */
function resolveRef(ref: JsonValue, root: JsonObject): JsonValue {
  const components = typeof ref === "string" ? ref.split("/") : [];
  if (components[0] !== "#") {
    throw new YianTypeError("ref paths are expected to be URI fragments, meaning they should start with #.");
  }
  let node: JsonValue = root;
  for (const component of components.slice(1)) {
    if (isPlainObject(node) && Object.hasOwn(node, component)) {
      node = node[component]!;
    } else if (Array.isArray(node) && /^\d+$/.test(component) && Number(component) < node.length) {
      node = node[Number(component)]!;
    } else {
      throw new YianTypeError(`Reference '${String(ref)}' not found.`);
    }
  }
  return node;
}

/**
 * Return a copy of `object` without `title` keywords, keeping a property named `title` (an object
 * directly under `properties`). It walks object values only; arrays and scalars are kept as they are.
 */
function removeTitles(object: JsonObject, parentKey: string): JsonObject {
  const result: JsonObject = {};
  for (const key of Object.keys(object)) {
    const value = object[key]!;
    if (key === "title" && !(isPlainObject(value) && parentKey === "properties")) continue;
    put(result, key, isPlainObject(value) ? removeTitles(value, key) : value);
  }
  return result;
}

/**
 * Return a copy of a JSON schema with each string or number `const` written as a one-value `enum`.
 *
 * Gemini's `responseJsonSchema` lists `enum` (for strings and numbers) but not `const`, and
 * `{const: v}` and `{enum: [v]}` accept the same values. A boolean or `null` `const` is left as
 * written, and so is one whose existing `enum` lacks `v` (members compared as JSON values, an int
 * never equal to a float). It rewrites the root and the subschemas under `properties`, `$defs`,
 * `items`, `prefixItems`, `additionalProperties`, `anyOf`, `oneOf` and `allOf`.
 *
 * @param schema The JSON schema; it is not changed.
 * @returns The rewritten copy.
 */
export function constAsEnum(schema: JsonObject): JsonObject {
  const result = copyJson(schema);
  const stack: JsonValue[] = [result];
  while (stack.length > 0) {
    const node = stack.pop()!;
    if (!isPlainObject(node)) continue;
    const value = node["const"];
    if (typeof value === "string" || typeof value === "bigint" || typeof value === "number") {
      // `logJson` writes an int and a float apart (`1` and `1.0`).
      const wanted = logJson(value);
      const members = node["enum"];
      const matches = Array.isArray(members) && members.some((member) => logJson(member) === wanted);
      if (members === undefined || members === null || matches) {
        delete node["const"];
        node["enum"] = [value];
      }
    }
    stack.push(...childSchemas(node));
  }
  return result;
}

/**
 * Return the subschemas `constAsEnum`, `moveAzureKeywords` and `withinAnthropicGrammarLimits`
 * visit under `node`: the values of `properties` and `$defs`, the `items` and
 * `additionalProperties` objects, and the members of `prefixItems`, `anyOf`, `oneOf` and `allOf`.
 */
function childSchemas(node: JsonObject): JsonValue[] {
  const children: JsonValue[] = [];
  for (const key of ["properties", "$defs"]) {
    const map = node[key];
    if (isPlainObject(map)) children.push(...Object.values(map));
  }
  for (const key of ["items", "additionalProperties"]) {
    const sub = node[key];
    if (isPlainObject(sub)) children.push(sub);
  }
  for (const key of ["prefixItems", "anyOf", "oneOf", "allOf"]) {
    const list = node[key];
    if (Array.isArray(list)) children.push(...list);
  }
  return children;
}

/**
 * Return a copy of a JSON schema in the form OpenAI's strict structured output accepts.
 *
 * Every `type: "object"` without `additionalProperties` gets `additionalProperties: false` (an
 * explicit `true` stays, so an open schema stays open); every `properties` map makes all its keys
 * `required`; a `default: null` is dropped; a one-entry `allOf` is merged into its node, the
 * entry's keys winning; a `$ref` with sibling keys is replaced by its definition with the
 * siblings kept over it. A bare `{$ref}` and the `$defs` stay. It visits the `$defs` and
 * `definitions` values, the `properties` values, an `items` object and the `anyOf` and `allOf`
 * members. Ported from the openai SDK's `lib/_pydantic.py` (`_ensure_strict_json_schema`) (see
 * NOTICE).
 *
 * @param schema The JSON schema; it is not changed.
 * @returns The strict copy.
 * @throws {TypeError} For a non-object where a schema is expected, a mixed `$ref` that is not a
 *   `#/` path, or one that names no object in the schema.
 */
export function strictJsonSchema(schema: JsonObject): JsonObject {
  const result = copyJson(schema);
  return makeStrict(result, "#", result);
}

/** Make `node`, the subschema of `root` at `path`, strict in place, and return it. */
function makeStrict(node: JsonValue, path: string, root: JsonObject): JsonObject {
  const object = expectSchema(node, path);
  for (const key of ["$defs", "definitions"]) {
    const map = object[key];
    if (isPlainObject(map)) for (const name of Object.keys(map)) makeStrict(map[name]!, `${path}/${key}/${name}`, root);
  }
  if (object["type"] === "object" && !Object.hasOwn(object, "additionalProperties")) {
    object["additionalProperties"] = false;
  }
  const properties = object["properties"];
  if (isPlainObject(properties)) {
    object["required"] = Object.keys(properties);
    for (const key of Object.keys(properties)) makeStrict(properties[key]!, `${path}/properties/${key}`, root);
  }
  const items = object["items"];
  if (isPlainObject(items)) makeStrict(items, `${path}/items`, root);
  const anyOf = object["anyOf"];
  if (Array.isArray(anyOf)) anyOf.forEach((member, i) => makeStrict(member, `${path}/anyOf/${i}`, root));
  const allOf = object["allOf"];
  if (Array.isArray(allOf) && allOf.length === 1) {
    const entry = makeStrict(allOf[0]!, `${path}/allOf/0`, root);
    for (const key of Object.keys(entry)) put(object, key, entry[key]!);
    delete object["allOf"];
  } else if (Array.isArray(allOf)) {
    allOf.forEach((entry, i) => makeStrict(entry, `${path}/allOf/${i}`, root));
  }
  if (object["default"] === null) delete object["default"];
  if (Object.hasOwn(object, "$ref") && Object.keys(object).length > 1) {
    // Strict mode rejects a `$ref` with siblings, so the definition is inlined under them; the
    // inlined copy may not be strict yet, so the node is walked again.
    const definition = copyJson(strictRefTarget(object["$ref"]!, root));
    for (const key of Object.keys(definition)) if (!Object.hasOwn(object, key)) put(object, key, definition[key]!);
    delete object["$ref"];
    return makeStrict(object, path, root);
  }
  return object;
}

/** Return the object a `#/a/b` ref names in `root`. */
function strictRefTarget(ref: JsonValue, root: JsonObject): JsonObject {
  if (typeof ref !== "string" || !ref.startsWith("#/")) {
    throw new YianTypeError(`Unexpected $ref format ${encodeBody(ref)}; Does not start with #/`);
  }
  let node: JsonObject = root;
  for (const key of ref.slice(2).split("/")) {
    const next = Object.hasOwn(node, key) ? node[key] : undefined;
    if (!isPlainObject(next)) throw new YianTypeError(`Reference '${ref}' not found.`);
    node = next;
  }
  return node;
}

/**
 * Return `value` when it is an object, such as a schema or a `$defs` or `properties` map.
 *
 * @throws {TypeError} `expected a JSON Schema object at <path>` otherwise.
 */
function expectSchema(value: JsonValue, path: string): JsonObject {
  if (!isPlainObject(value)) throw new YianTypeError(`expected a JSON Schema object at ${path}`);
  return value;
}

/** Return whether `value` is falsy: `null`, `false`, a zero, `""`, `[]` or `{}`. */
function isFalsy(value: JsonValue): boolean {
  if (Array.isArray(value)) return value.length === 0;
  if (isPlainObject(value)) return Object.keys(value).length === 0;
  return value === null || value === false || value === "" || value === 0 || value === 0n;
}

/** Return the `{key: value, …}` note for keywords moved into a description, values as JSON, in key order. */
function keywordNote(keywords: JsonObject): string {
  return `{${Object.keys(keywords)
    .map((key) => `${key}: ${encodeBody(keywords[key])}`)
    .join(", ")}}`;
}

/** The keywords Azure OpenAI's strict structured output rejects, in the order their note lists them. */
export const AZURE_STRICT_UNSUPPORTED: readonly string[] = Object.freeze([
  "minLength",
  "maxLength",
  "pattern",
  "format",
  "minimum",
  "maximum",
  "multipleOf",
  "patternProperties",
  "unevaluatedProperties",
  "propertyNames",
  "minProperties",
  "maxProperties",
  "unevaluatedItems",
  "contains",
  "minContains",
  "maxContains",
  "minItems",
  "maxItems",
  "uniqueItems",
]);

/**
 * Return a copy of a JSON schema with the keywords Azure's strict mode rejects moved into
 * descriptions, or `null` when it has none.
 *
 * Each subschema loses the `AZURE_STRICT_UNSUPPORTED` keywords it holds and states them, in that
 * list's order, as a `{key: <JSON value>, …}` note: its `description` when that is absent, empty or
 * not a string, else after the description and a blank line. It visits the root and the subschemas
 * under `properties`, `$defs`, `items`, `prefixItems`, `additionalProperties`, `anyOf`, `oneOf` and
 * `allOf`, so a property named like a keyword is kept.
 *
 * @param schema The JSON schema, usually `strictJsonSchema`'s result; it is not changed.
 * @returns The rewritten copy, or `null` when no subschema holds a listed keyword.
 */
export function moveAzureKeywords(schema: JsonObject): JsonObject | null {
  const result = copyJson(schema);
  let moved = false;
  const stack: JsonValue[] = [result];
  while (stack.length > 0) {
    const node = stack.pop()!;
    if (!isPlainObject(node)) continue;
    const removed: JsonObject = {};
    for (const key of AZURE_STRICT_UNSUPPORTED) {
      if (!Object.hasOwn(node, key)) continue;
      removed[key] = node[key]!;
      delete node[key];
    }
    if (Object.keys(removed).length > 0) {
      moved = true;
      const description = node["description"];
      const note = keywordNote(removed);
      node["description"] = typeof description === "string" && description !== "" ? `${description}\n\n${note}` : note;
    }
    stack.push(...childSchemas(node));
  }
  return moved ? result : null;
}

// Anthropic's explicit limits on the strict schemas of one request ("Schema complexity limits").
const ANTHROPIC_MAX_OPTIONAL = 24;
const ANTHROPIC_MAX_UNIONS = 16;

/**
 * Return whether `schemas`, the strict schemas of one Anthropic request (its output format and its
 * strict tools' parameters), stay within the explicit limits of Anthropic's structured output,
 * summed over all of them: at most 24 optional parameters, and at most 16 with a union type.
 *
 * An optional parameter is a key of an object's `properties` its `required` doesn't list. A union
 * is a subschema below a root with an `anyOf` or a `type` array: a parameter's, an array's
 * `items` or a `$defs` entry. Every subschema `childSchemas` reaches counts once, where it is
 * written, not once per `$ref` to it. The API has further limits it doesn't publish, so a schema
 * within these can still be refused.
 *
 * @param schemas The JSON schemas, sent as they are; only read.
 */
export function withinAnthropicGrammarLimits(schemas: readonly JsonObject[]): boolean {
  let optional = 0;
  let unions = 0;
  const stack: [JsonValue, boolean][] = schemas.map((schema) => [schema, true]);
  while (stack.length > 0) {
    const [node, root] = stack.pop()!;
    if (!isPlainObject(node)) continue;
    if (!root && (Array.isArray(node["anyOf"]) || Array.isArray(node["type"]))) unions += 1;
    const properties = node["properties"];
    if (isPlainObject(properties)) {
      const required = Array.isArray(node["required"]) ? node["required"] : [];
      optional += Object.keys(properties).filter((key) => !required.includes(key)).length;
    }
    for (const child of childSchemas(node)) stack.push([child, false]);
  }
  return optional <= ANTHROPIC_MAX_OPTIONAL && unions <= ANTHROPIC_MAX_UNIONS;
}

/** The string formats Anthropic's structured output accepts. */
const ANTHROPIC_STRING_FORMATS = new Set([
  "date-time",
  "time",
  "date",
  "duration",
  "email",
  "hostname",
  "uri",
  "ipv4",
  "ipv6",
  "uuid",
]);

/**
 * Return a JSON schema rebuilt in the subset Anthropic's structured output accepts.
 *
 * Keywords are kept in a fixed order: `$defs` (each definition rebuilt), then either a `$ref`
 * alone (its siblings dropped) or `anyOf` (from `anyOf`, else `oneOf`), `allOf` or `type`, then
 * an array `enum`, `description` and `title`. An `object` gets its rebuilt `properties` (`{}` when
 * absent), `additionalProperties: false` (an open object is closed) and its `required`; a
 * `string` keeps a supported `format` and drops a falsy one; an `array` keeps
 * its rebuilt `items` and a `minItems` of 0 or 1. Every other keyword is stated in the description
 * as a `{key: <JSON value>, …}` note, in the schema's key order, after the description and a blank
 * line when there is a string one.
 * Ported from the anthropic SDK's `lib/_parse/_transform.py` (`transform_schema`) (see NOTICE).
 *
 * @param schema The JSON schema; it is not changed.
 * @returns The rebuilt schema.
 * @throws {TypeError} For a non-object where a schema is expected, a subschema with none of
 *   `type`, `anyOf`, `oneOf` and `allOf` (such as the `{}` of an `Any`), or a `type` that is not
 *   one of JSON Schema's type names.
 */
export function anthropicOutputSchema(schema: JsonObject): JsonObject {
  return anthropicSchema(schema, "#");
}

/** Return `anthropicOutputSchema` of `schema`, the subschema at `path`. */
function anthropicSchema(schema: JsonValue, path: string): JsonObject {
  const out: JsonObject = {};
  const src: JsonObject = { ...expectSchema(schema, path) };
  /** Remove `key` from `src` and return its value, `null` when absent. */
  const take = (key: string): JsonValue => {
    const value = src[key] ?? null;
    delete src[key];
    return value;
  };
  const defs = take("$defs");
  if (defs !== null) {
    const map = expectSchema(defs, `${path}/$defs`);
    const result: JsonObject = {};
    for (const name of Object.keys(map)) put(result, name, anthropicSchema(map[name]!, `${path}/$defs/${name}`));
    out["$defs"] = result;
  }
  const ref = take("$ref");
  if (ref !== null) {
    out["$ref"] = ref;
    return out;
  }
  const type = take("type");
  const anyOf = take("anyOf");
  const oneOf = take("oneOf");
  const allOf = take("allOf");
  const members = (list: JsonValue[], key: string) => list.map((m, i) => anthropicSchema(m, `${path}/${key}/${i}`));
  if (Array.isArray(anyOf)) out["anyOf"] = members(anyOf, "anyOf");
  else if (Array.isArray(oneOf)) out["anyOf"] = members(oneOf, "oneOf");
  else if (Array.isArray(allOf)) out["allOf"] = members(allOf, "allOf");
  else if (type === null) throw new YianTypeError("Schema must have a 'type', 'anyOf', 'oneOf', or 'allOf' field.");
  else out["type"] = type;
  const enumValues = take("enum");
  if (Array.isArray(enumValues)) out["enum"] = enumValues;
  const description = take("description");
  if (description !== null) out["description"] = description;
  const title = take("title");
  if (title !== null) out["title"] = title;
  switch (type) {
    case "object": {
      const properties = expectSchema(take("properties") ?? {}, `${path}/properties`);
      const result: JsonObject = {};
      for (const key of Object.keys(properties)) {
        put(result, key, anthropicSchema(properties[key]!, `${path}/properties/${key}`));
      }
      out["properties"] = result;
      take("additionalProperties");
      out["additionalProperties"] = false;
      const required = take("required");
      if (required !== null) out["required"] = required;
      break;
    }
    case "string": {
      // An unsupported format goes back into `src`, last, to be noted with the other keywords.
      const format = take("format");
      if (typeof format === "string" && ANTHROPIC_STRING_FORMATS.has(format)) out["format"] = format;
      else if (!isFalsy(format)) src["format"] = format;
      break;
    }
    case "array": {
      const items = take("items");
      if (items !== null) out["items"] = anthropicSchema(items, `${path}/items`);
      const minItems = take("minItems");
      const numeric = typeof minItems === "bigint" || typeof minItems === "number";
      if (numeric && (Number(minItems) === 0 || Number(minItems) === 1)) out["minItems"] = minItems;
      else if (minItems !== null) src["minItems"] = minItems;
      break;
    }
    case null:
    case "boolean":
    case "integer":
    case "number":
    case "null":
      break;
    default:
      throw new YianTypeError(`unsupported JSON Schema type ${encodeBody(type)}`);
  }
  if (Object.keys(src).length > 0) {
    const prefix = typeof description === "string" ? `${description}\n\n` : "";
    out["description"] = prefix + keywordNote(src);
  }
  return out;
}

/** What a keyword of JSON Schema draft 2020-12 holds: subschemas, or a value of one form. */
type KeywordForm =
  | "schema"
  | "schemas"
  | "named schemas"
  | "named schemas or names"
  | "type"
  | "text"
  | "id"
  | "anchor"
  | "flag"
  | "named flags"
  | "list"
  | "names"
  | "named names"
  | "number"
  | "above zero"
  | "count";

/**
 * The keywords of draft 2020-12 by what its meta-schema says they hold, those it only keeps from
 * older drafts included. `const` and `default` hold any value, and no other key is checked.
 */
const KEYWORDS: ReadonlyMap<string, KeywordForm> = new Map(
  Object.entries({
    schema: ["additionalProperties", "contains", "contentSchema", "else", "if", "items", "not", "propertyNames", "then", "unevaluatedItems", "unevaluatedProperties"],
    schemas: ["allOf", "anyOf", "oneOf", "prefixItems"],
    "named schemas": ["$defs", "definitions", "dependentSchemas", "patternProperties", "properties"],
    "named schemas or names": ["dependencies"],
    type: ["type"],
    id: ["$id"],
    anchor: ["$anchor", "$dynamicAnchor", "$recursiveAnchor"],
    "named flags": ["$vocabulary"],
    text: ["$comment", "$dynamicRef", "$recursiveRef", "$ref", "$schema", "contentEncoding", "contentMediaType", "description", "format", "pattern", "title"],
    flag: ["deprecated", "readOnly", "uniqueItems", "writeOnly"],
    list: ["enum", "examples"],
    names: ["required"],
    "named names": ["dependentRequired"],
    number: ["exclusiveMaximum", "exclusiveMinimum", "maximum", "minimum"],
    "above zero": ["multipleOf"],
    count: ["maxContains", "maxItems", "maxLength", "maxProperties", "minContains", "minItems", "minLength", "minProperties"],
  } satisfies Record<KeywordForm, readonly string[]>).flatMap(([form, keys]) => keys.map((key) => [key, form as KeywordForm] as const)),
);

/** The forms that hold many subschemas, in a list or by name. */
const MANY_SCHEMAS: ReadonlySet<KeywordForm | undefined> = new Set(["schemas", "named schemas", "named schemas or names"]);

/**
 * Return a copy of a tool's schema with the keywords OpenAI and Azure ask for, left empty:
 * `properties: {}` for a root object without `properties`, and `items: {}` for an array without
 * `items`, wherever a schema holds one.
 *
 * Both APIs refuse the whole request otherwise: `object schema missing properties` and `array schema
 * missing items`. Neither keyword rules anything out. Beside `unevaluatedItems`, `items: {}` lets in
 * what that one would refuse, and the APIs take no such array without `items`. An object below the
 * root is left as it is, since the APIs take it without `properties`. `typeToSchema` writes both
 * keywords itself, so this is for a schema a host or an MCP server wrote.
 *
 * @param schema The tool's JSON schema; it is not changed.
 * @returns The filled copy.
 */
export function openAIToolSchema(schema: JsonObject): JsonObject {
  const result = copyJson(schema);
  if (result["type"] === "object" && !Object.hasOwn(result, "properties")) result["properties"] = {};
  const stack: JsonValue[] = [result];
  while (stack.length > 0) {
    const node = stack.pop()!;
    if (!isPlainObject(node)) continue;
    const type = node["type"];
    const isArray = type === "array" || (Array.isArray(type) && type.includes("array"));
    if (isArray && !Object.hasOwn(node, "items")) node["items"] = {};
    for (const [key, value] of Object.entries(node)) {
      const form = KEYWORDS.get(key);
      if (form === "schema") stack.push(value);
      if (!MANY_SCHEMAS.has(form)) continue;
      // Not spread: a call with 150,000 arguments overflows Node's stack.
      for (const child of Object.values(value ?? {})) stack.push(child);
    }
  }
  return result;
}

const TYPE_NAMES: ReadonlySet<unknown> = new Set(["array", "boolean", "integer", "null", "number", "object", "string"]);

const isNumber = (value: unknown): value is number | bigint => typeof value === "number" || typeof value === "bigint";
const isSchema = (value: unknown): value is JsonObject | boolean => isPlainObject(value) || typeof value === "boolean";
/** Whether `value` is a list whose items `is` takes, no two of them the same. */
const isSetOf = (value: unknown, is: (item: unknown) => boolean): value is readonly unknown[] =>
  Array.isArray(value) && value.every(is) && new Set(value).size === value.length;
const isNames = (value: unknown) => isSetOf(value, (item) => typeof item === "string");

/** Whether `value` has a keyword's form; a subschema inside it is checked when the walk gets there. */
const HAS_FORM: Readonly<Record<KeywordForm, (value: unknown) => boolean>> = {
  schema: isSchema,
  schemas: (value) => Array.isArray(value) && value.length > 0,
  "named schemas": isPlainObject,
  "named schemas or names": (value) => isPlainObject(value) && Object.values(value).every((each) => !Array.isArray(each) || isNames(each)),
  type: (value) => TYPE_NAMES.has(value) || (isSetOf(value, (item) => TYPE_NAMES.has(item)) && value.length > 0),
  text: (value) => typeof value === "string",
  id: (value) => typeof value === "string" && /^[^#]*#?$/.test(value),
  anchor: (value) => typeof value === "string" && /^[A-Za-z_][-A-Za-z0-9._]*$/.test(value),
  flag: (value) => typeof value === "boolean",
  "named flags": (value) => isPlainObject(value) && Object.values(value).every((each) => typeof each === "boolean"),
  list: Array.isArray,
  names: isNames,
  "named names": (value) => isPlainObject(value) && Object.values(value).every(isNames),
  number: isNumber,
  "above zero": (value) => isNumber(value) && value > 0,
  count: (value) => isNumber(value) && value >= 0 && (typeof value === "bigint" || Number.isInteger(value)),
};

/** The keywords a provider refuses at the root of a tool's schema: Anthropic the first three, OpenAI all. */
const REFUSED_AT_ROOT = ["oneOf", "anyOf", "allOf", "enum", "not"];

/** The names Anthropic takes for a top-level property of a tool's schema. */
const PROPERTY_NAME = /^[A-Za-z0-9_.-]{1,64}$/;

/**
 * Return why a provider refuses `schema` as a tool's parameters, or `null` when none is known to:
 * for a schema another program wrote, whose tool would fail every request that offers it. The text
 * goes on from the tool's name, and may hold what the schema does, cut (`shownPart`).
 *
 * The rules are the strictest provider's, as those for a tool's name are, so a tool is offered to
 * every model or to none:
 *
 * - the root has no `oneOf`, `anyOf`, `allOf`, `enum` or `not`;
 * - each top-level property's name is 1 to 64 letters, digits, `_`, `.` and `-`;
 * - each keyword holds what draft 2020-12's meta-schema says (`KEYWORDS`), whichever draft the
 *   schema names, as Anthropic checks it;
 * - a `$ref` within the schema (`#...`) names a schema in it.
 *
 * It is checked by hand, never compiled or run: a validator builds code from a schema, and a
 * server's `pattern` may take exponential time to match. One walk reads each value once.
 */
export function toolSchemaFault(schema: JsonObject): string | null {
  const atRoot = REFUSED_AT_ROOT.find((key) => Object.hasOwn(schema, key));
  if (atRoot !== undefined) return `its input schema has \`${atRoot}\` at the root`;
  const properties = schema["properties"];
  const named = isPlainObject(properties) ? Object.keys(properties).find((name) => !PROPERTY_NAME.test(name)) : undefined;
  if (named !== undefined) {
    return `its input schema has the property ${shownPart(named)}, whose name isn't 1 to 64 of A-Z a-z 0-9 _ . -`;
  }
  const anchors = new Set<string>();
  const refs: { ref: string; base: JsonObject }[] = [];
  // A subschema with the place it is at, and the nearest schema around it with an id of its own,
  // which its refs start from.
  const stack: { node: JsonValue; at: string; base: JsonObject }[] = [{ node: schema, at: "", base: schema }];
  while (stack.length > 0) {
    const { node, at, base: outer } = stack.pop()!;
    if (typeof node === "boolean") continue;
    if (!isPlainObject(node)) return notASchema(at, node);
    const id = node["$id"];
    const base = typeof id === "string" && !id.startsWith("#") ? node : outer;
    for (const [key, value] of Object.entries(node) as [string, JsonValue][]) {
      const form = KEYWORDS.get(key);
      if (form === undefined) continue;
      const place = at === "" ? key : `${at}.${key}`;
      const push = (entries: [string, JsonValue][]) => {
        for (const [name, child] of entries.reverse()) stack.push({ node: child, at: `${place}.${name}`, base });
      };
      if (!HAS_FORM[form](value)) return notASchema(place, value);
      if (form === "schema") stack.push({ node: value, at: place, base });
      else if (form === "schemas" || form === "named schemas") push(Object.entries(value as JsonObject));
      else if (form === "named schemas or names") push(Object.entries(value as JsonObject).filter(([, each]) => !Array.isArray(each)));
      else if (key === "$ref" && (value as string).startsWith("#")) refs.push({ ref: value as string, base });
      else if (key === "$anchor" || key === "$dynamicAnchor") anchors.add(`#${value as string}`);
    }
  }
  const lost = refs.find(({ ref, base }) => !anchors.has(ref) && !isSchema(pointedTo(ref, base)) && !isSchema(pointedTo(ref, schema)));
  return lost === undefined ? null : `its input schema's $ref ${shownPart(lost.ref)} points to nothing`;
}

/** The fault of a schema that holds `value` at `place`, where JSON Schema takes another. */
function notASchema(place: string, value: JsonValue): string {
  return `its input schema isn't valid JSON Schema: ${cutPart(place)} is ${shownPart(value)}`;
}

/** The most characters a fault shows of a place in a schema, or of a value there. */
const SHOWN_PART_CHARS = 200;

/** Return `text`, cut to `SHOWN_PART_CHARS`. */
function cutPart(text: string): string {
  return text.length <= SHOWN_PART_CHARS ? text : `${text.slice(0, SHOWN_PART_CHARS).toWellFormed()}…`;
}

/** A value of a schema as JSON, cut. */
function shownPart(value: JsonValue): string {
  return cutPart(encodeBody(value, "a tool's schema"));
}

/** What the local ref `ref`, `#` and a JSON pointer, names in `root`; `undefined` for nothing. */
function pointedTo(ref: string, root: JsonObject): JsonValue | undefined {
  if (ref === "#") return root;
  if (!ref.startsWith("#/")) return undefined;
  let node: JsonValue | undefined = root;
  for (const part of ref.slice(2).split("/")) {
    let key: string;
    try {
      key = decodeURIComponent(part).replaceAll("~1", "/").replaceAll("~0", "~");
    } catch {
      return undefined;
    }
    if (typeof node !== "object" || node === null || !Object.hasOwn(node, key)) return undefined;
    node = (node as JsonObject)[key];
  }
  return node;
}
