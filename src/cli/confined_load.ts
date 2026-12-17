/**
 * Loading a flow confined to a root folder, as `yian check --root` does and `yian chat`'s
 * assistant does with the flows it reads and writes: the flow, its `uses:` children and its
 * `./file.ts:fn` CODE references must all be inside the root. A flow template is inspected under
 * the same rules (`inspectConfined`).
 *
 * Knows about: compose (the loader and the source parser), the platform's path helpers and the
 * file system.
 */

import { realpathSync, statSync } from "node:fs";
import { dirname, relative, resolve } from "node:path";

import type { ComposedFlow } from "../compose/build/pipeline.ts";
import { LoadError } from "../compose/helpers/errors.ts";
import { inspectTemplate, loadFlow, type LoadOptions, reservedName, type TemplateReport, usesRefHint } from "../compose/loader.ts";
import { parseSourceDocument } from "../compose/parse/file.ts";
import type { Env } from "../defaults.ts";
import { Diagnostic, reprText } from "../diagnostics.ts";
import { isSystemError, leavesRoot, resolvedPath, statOrNull } from "../platform.ts";
import { isRecord, type Value } from "../typesys/values.ts";
import { NotTextError, readFlowFile } from "./startup.ts";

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
 * Load `text`, the flow at `path` (on disk, or a draft not yet written), from inside `root`,
 * labelled with its path relative to `root`, filled by `fills`; its `uses:` children load the
 * same way, each ref only from `<ref>.yaml` resolved against the importing file's real folder (a
 * filled flow's flow template's), as `yian run` resolves it (an absolute ref as written). Every
 * `./file.ts:fn` CODE reference and each file a filling's chain reads must resolve inside `root`
 * too.
 *
 * The loader puts the `uses:` alias frame on a child's `LoadError` and turns anything else a child
 * throws into a `compose.load` error there.
 *
 * @param root The resolved root directory.
 * @throws {LoadError} `compose.outside_root` for a flow outside `root`; `compose.load` for a flow
 *   whose YAML doesn't parse, that sets `system.paths`, or that doesn't load.
 * @throws {Error} A reference cycle.
 */
export async function loadConfinedText(
  root: string,
  path: string,
  text: string,
  env: Env,
  fills: RootFills = {},
): Promise<ComposedFlow> {
  return loadConfinedSource(root, path, text.replace(/\r\n?/g, "\n"), new Set(), env, new Map(), fills);
}

/**
 * Return `path` resolved (`resolveFlowPath`), refusing a path outside `root` before anything
 * reads it, so a check confined to `root` never opens a file outside it.
 *
 * @throws {LoadError} `compose.outside_root` for a path outside `root`.
 */
function confinedPath(root: string, path: string): string {
  const resolved = resolveFlowPath(path);
  confinedLabel(root, resolved);
  return resolved;
}

/**
 * Read the flow file at `path` as `readFlowText` does, and return its text. The path is checked before the
 * read, as `confinedPath` checks it; a file or folder on it swapped for a symlink since opens another file, so
 * the file that was read must be inside `root` too, and the path must still resolve to it.
 *
 * @throws {LoadError} `compose.outside_root` for a path outside `root`; `compose.load` for a file that changed.
 * @throws {Error} As `readFlowText` throws.
 */
export async function readConfinedText(root: string, path: string): Promise<string> {
  const resolved = confinedPath(root, path);
  const { text, opened, dev, ino } = await readFlowFile(resolved);
  // Told by the descriptor: the path can be swapped back, and out again between its resolving and its stat.
  if (opened !== null) confinedLabel(root, opened);
  const now = statSync(confinedPath(root, path), { bigint: true, throwIfNoEntry: false });
  if (now?.dev !== dev || now.ino !== ino) {
    const message = `${confinedLabel(root, resolved)} changed while it was read; load the flow again`;
    throw new LoadError(new Diagnostic({ code: "compose.load", message }));
  }
  return text;
}

/**
 * Inspect `text`, the flow at `path`, as `loadConfinedText` would hold it to `root`, compiling
 * nothing (`inspectTemplate`), with the root's `fills`: a path outside `root` is refused before
 * the inspect, each file of a filling's chain must be inside `root`, and a flow template that sets
 * `system.paths`, the base of a filling included, is refused as a flow that sets it is.
 *
 * @throws {LoadError} As `loadConfinedText` throws for these, and as `inspectTemplate` throws.
 */
export async function inspectConfined(
  root: string,
  path: string,
  text: string,
  env: Env,
  fills: RootFills = {},
): Promise<TemplateReport> {
  const resolved = resolveFlowPath(path);
  const sourceLabel = flowLabel(root, resolved);
  const options = { sourceLabel, baseDir: dirname(resolved), codeRoot: root, env, ...fills };
  const report = await inspectTemplate(text.replace(/\r\n?/g, "\n"), options);
  if (setsSystemPaths(report.value)) throw systemPathsError();
  return report;
}

/**
 * Return the label of the flow file at `resolved` (`confinedLabel`), refusing a name that a run's record
 * keeps: `loadFlow` would take a file named `<flow>` for a text without a name.
 *
 * @throws {LoadError} `compose.outside_root` for a path outside `root`; `compose.load` for such a name.
 */
function flowLabel(root: string, resolved: string): string {
  const shown = confinedLabel(root, resolved);
  const reserved = reservedName(resolved);
  if (reserved !== null) throw new LoadError(new Diagnostic({ code: "compose.load", message: reserved }));
  return shown;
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
 * Load the flow at `path`, from `text` when given, else read from the file (a child's), as
 * `loadConfinedText` describes.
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
  const shown = flowLabel(root, resolved);
  if (loading.has(resolved)) throw new Error(`flow-reference cycle at ${shown}`);
  // One flow per file serves every importer, as the default file resolver does: the loader copies
  // a child per alias, and a file reached along several paths (a diamond) would otherwise load
  // once per path, exponentially many times. Only finished flows are kept; any failure ends the load.
  const done = loaded.get(resolved);
  if (done !== undefined) return done;
  const text = given ?? (await readConfinedText(root, resolved));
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
      if (!(error instanceof NotTextError)) throw error;
      throw new Error(`can't read ${relative(root, childPath)}: ${error.reason}`, { cause: error });
    }
  };
  // `CodeNode.check()` resolves a `./file.ts:fn` reference against `baseDir`, here and in a child,
  // and refuses one outside `codeRoot`; a child is loaded here, so it gets the root too.
  const flow = await loadFlow(text, { childResolver, sourceLabel: shown, baseDir: dir, codeRoot: root, env, ...fills });
  // Given text isn't the file's, so it is never the flow for that path.
  if (given === null) loaded.set(resolved, flow);
  return flow;
}
