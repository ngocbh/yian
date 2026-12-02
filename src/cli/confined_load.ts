/**
 * Loading a flow confined to a root folder, as `yian check --root` does and `yian chat`'s
 * assistant does with the flows it reads and writes: the flow, its `uses:` children and its
 * `./file.ts:fn` CODE references must all be inside the root. A flow template is inspected under
 * the same rules (`inspectConfined`), and `layerPath` names the files of its chain as both list them.
 *
 * Knows about: compose (the loader and the source parser), the platform's path helpers and the
 * file system.
 */

import { realpathSync } from "node:fs";
import { dirname, join, normalize, relative, resolve } from "node:path";

import type { ComposedFlow } from "../compose/build/pipeline.ts";
import { LoadError } from "../compose/helpers/errors.ts";
import { FILL_LAYER } from "../compose/host_layer.ts";
import { inspectTemplate, loadFlow, type LoadOptions, type TemplateReport, usesRefHint } from "../compose/loader.ts";
import { parseSourceDocument } from "../compose/parse/file.ts";
import type { Env } from "../defaults.ts";
import { Diagnostic, reprText } from "../diagnostics.ts";
import { isSystemError, leavesRoot, resolvedPath, statOrNull } from "../platform.ts";
import { isRecord, type Value } from "../typesys/values.ts";
import { NotUtf8Error, readFlowText } from "./startup.ts";

/** The fills a root load takes (`loadFlow`'s `fill`, `fillText` and `id`); a child never takes them. */
export type RootFills = Pick<LoadOptions, "fill" | "fillText" | "id">;

/**
 * Return `path` resolved without requiring it to exist (the real path of its longest existing
 * prefix, with the rest appended), except that a symlink loop throws its `ELOOP` system error.
 */
export function resolveFlowPath(path: string): string {
  try {
    return realpathSync(path);
  } catch (error) {
    if (!isSystemError(error) || error.code === "ELOOP") throw error;
    return resolvedPath(path);
  }
}

/**
 * Load the flow at `path` from inside `root`, labelled with its path relative to `root`; its
 * `uses:` children load the same way, each ref only from `<ref>.yaml` resolved against the
 * importing file's real folder (a filled flow's flow template's), as `yian run` resolves it (an
 * absolute ref as written). Every `./file.ts:fn` CODE reference and each file a filling's chain
 * reads must resolve inside `root` too.
 *
 * The loader puts the `uses:` alias frame on a child's `LoadError` and turns anything else a child
 * throws into a `compose.load` error there.
 *
 * @param root The resolved root directory.
 * @param loading The resolved paths of the flows importing this one.
 * @throws {LoadError} `compose.outside_root` for a flow outside `root`; `compose.load` for a flow
 *   whose YAML doesn't parse, that sets `system.paths`, or that doesn't load.
 * @throws {Error} A reference cycle.
 * @throws {NotUtf8Error} When the flow isn't UTF-8 text.
 * @throws {Error} A system error when the flow can't be read.
 */
export async function loadConfined(
  root: string,
  path: string,
  loading: ReadonlySet<string>,
  env: Env,
): Promise<ComposedFlow> {
  return loadConfinedSource(root, path, null, loading, env, new Map());
}

/**
 * Load `text`, a flow not on disk, as `loadConfined` would load it from `virtualPath`, filled by
 * `fills`: the path labels its diagnostics and its folder is where its `uses:` children and CODE
 * references resolve from.
 *
 * @param root The resolved root directory.
 * @throws As `loadConfined` throws, but never for reading the flow itself.
 */
export async function loadConfinedText(
  root: string,
  virtualPath: string,
  text: string,
  env: Env,
  fills: RootFills = {},
): Promise<ComposedFlow> {
  return loadConfinedSource(root, virtualPath, text.replace(/\r\n?/g, "\n"), new Set(), env, new Map(), fills);
}

/**
 * Inspect `text`, the flow at `path`, as `loadConfined` would hold it to `root`, compiling nothing
 * (`inspectTemplate`), with the root's `fills`: a path outside `root` is refused before the
 * inspect, each file of a filling's chain must be inside `root`, and a flow template that sets
 * `system.paths`, the base of a filling included, is refused as a flow that sets it is.
 *
 * @throws {LoadError} As `loadConfined` throws for these, and as `inspectTemplate` throws.
 */
export async function inspectConfined(
  root: string,
  path: string,
  text: string,
  env: Env,
  fills: RootFills = {},
): Promise<TemplateReport> {
  const resolved = resolveFlowPath(path);
  const sourceLabel = confinedLabel(root, resolved);
  const options = { sourceLabel, baseDir: dirname(resolved), codeRoot: root, env, ...fills };
  const report = await inspectTemplate(text.replace(/\r\n?/g, "\n"), options);
  if (setsSystemPaths(report.value)) throw systemPathsError();
  return report;
}

/**
 * Return the path of the layer labelled `label` in `report`, the flow at `path`'s chain: `path`
 * for the flow's own layer, else `path`'s folder joined with the label, which names a chain file
 * from the flow's folder.
 */
export function layerPath(report: TemplateReport, path: string, label: string): string {
  const own = report.chain[report.chain[0] === FILL_LAYER ? 1 : 0];
  return label === own ? path : normalize(join(dirname(path), label));
}

/**
 * Return `resolved`'s label, its path relative to `root`.
 *
 * @throws {LoadError} `compose.outside_root` for a path outside `root`.
 */
function confinedLabel(root: string, resolved: string): string {
  const shown = relative(root, resolved) || ".";
  if (leavesRoot(shown)) {
    const message = `${shown} is outside the root`;
    throw new LoadError(new Diagnostic({ code: "compose.outside_root", message }));
  }
  return shown;
}

/** Say whether `value`, a flow's top level, sets `system.paths`. */
function setsSystemPaths(value: Value): boolean {
  return isRecord(value) && isRecord(value["system"]) && Object.hasOwn(value["system"], "paths");
}

/** The refusal of a flow that sets `system.paths`, which a confined load wouldn't search. */
function systemPathsError(): LoadError {
  const message = "system.paths is not supported when loading confined to a folder; use a relative uses: path";
  return new LoadError(new Diagnostic({ code: "compose.load", message }));
}

/**
 * Load the flow at `path`, from `text` when given, else read from the file, as `loadConfined` describes.
 *
 * @param loaded The flows already loaded by this top-level load, by resolved path; a child found
 *   there is reused, and each child this loads is added.
 */
async function loadConfinedSource(
  root: string,
  path: string,
  given: string | null,
  loading: ReadonlySet<string>,
  env: Env,
  loaded: Map<string, ComposedFlow>,
  fills: RootFills = {},
): Promise<ComposedFlow> {
  // Resolved paths are compared, so a symlinked root (/var -> /private/var on macOS) works.
  const resolved = resolveFlowPath(path);
  const shown = confinedLabel(root, resolved);
  if (loading.has(resolved)) throw new Error(`flow-reference cycle at ${shown}`);
  // One flow per file serves every importer, as the default file resolver does: the loader copies
  // a child per alias, and a file reached along several paths (a diamond) would otherwise load
  // once per path, exponentially many times. Only finished flows are kept; any failure ends the load.
  const done = loaded.get(resolved);
  if (done !== undefined) return done;
  const text = given ?? readFlowText(resolved);
  // The loader doesn't search `system.paths` when given a child resolver, so such a flow would
  // load differently from `yian run`.
  if (setsSystemPaths(parseSourceDocument(text, shown).root.value)) throw systemPathsError();
  const dir = dirname(resolved);
  const importing = new Set([...loading, resolved]);
  const childResolver = async (ref: string, version: string | null, from: string): Promise<ComposedFlow> => {
    // Resolved from the folder of the file that wrote the ref (a filled flow's flow template's), as
    // the default file resolver resolves it, so an absolute ref is the file `yian run` loads.
    const childPath = resolveFlowPath(resolve(from, `${ref}.yaml`));
    // A missing child outside the root is reported as outside, by `loadConfinedSource`.
    const inside = !leavesRoot(relative(root, childPath));
    if (inside && !statOrNull(childPath)?.isFile()) {
      const yml = statOrNull(resolve(from, `${ref}.yml`))?.isFile() === true;
      throw new Error(`flow ${reprText(ref)} not found: ${relative(root, childPath)}${usesRefHint(ref, yml)}`);
    }
    try {
      // The loader holds the child to a pinned `@<version>`.
      return await loadConfinedSource(root, childPath, null, importing, env, loaded);
    } catch (error) {
      // Named from the root, as every child is; the error's own text is the absolute path.
      if (!(error instanceof NotUtf8Error)) throw error;
      throw new Error(`can't read ${relative(root, childPath)}: not UTF-8 text`, { cause: error });
    }
  };
  // `CodeNode.check()` resolves a `./file.ts:fn` reference against `baseDir`, here and in a child,
  // and refuses one outside `codeRoot`; a child is loaded here, so it gets the root too.
  const flow = await loadFlow(text, { childResolver, sourceLabel: shown, baseDir: dir, codeRoot: root, env, ...fills });
  // Given text isn't the file's, so it is never the flow for that path.
  if (given === null) loaded.set(resolved, flow);
  return flow;
}
