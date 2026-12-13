/** Saved connections of a test's own, with the run log of a run that uses them, and what such tests share. */

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

import type { Env } from "../../src/defaults.ts";
import { ApiKeyCredentials, ConnectionStore } from "../../src/llm_clients/auth/index.ts";
import { hostEnv } from "./mcp_helpers.ts";
import { chatText, type Replier, responsesText, type Sent } from "./run_state_fixtures.ts";

/** Answer `texts` in call order, repeating the last, each in the stream its URL's provider speaks. */
export function answers(...texts: string[]): Replier {
  return (sent, count) => {
    const text = texts[Math.min(count, texts.length) - 1]!;
    return new URL(sent.url).pathname.endsWith("/responses") ? responsesText(text) : chatText(text);
  };
}

/** The key a request sent: Azure's `api-key`, else the bearer token. */
export const keyOf = ({ headers }: Sent) => headers.get("api-key") ?? headers.get("authorization")?.replace(/^Bearer /, "");

/** An environment with `vars` set and its own saved connections, and a run log's path, all in the new folder `root`. */
export class ConnectionRig {
  readonly vars: Record<string, string>;
  readonly env: Env;
  readonly auth: string;
  readonly store: ConnectionStore;
  readonly log: string;

  constructor(root: string, vars: Record<string, string> = {}) {
    // The store refuses a folder others can read.
    mkdirSync(root, { mode: 0o700 });
    this.vars = vars;
    const base = hostEnv(root);
    this.env = (name) => this.vars[name] ?? base(name);
    this.auth = join(root, "auth.json");
    this.store = new ConnectionStore(null, { env: this.env });
    this.log = join(root, "run.jsonl");
  }

  /** Save the connection `name` with `key`, by default one to OpenAI with a model; return its id. */
  async save(name: string, key: string, fields: { provider?: string; endpoint?: string; model?: string } = {}): Promise<string> {
    const { provider = "openai", model = "gpt-x", endpoint } = fields;
    const { connection } = await this.store.add(name, { provider, credentials: new ApiKeyCredentials(key), model, endpoint });
    return connection.id;
  }

  /** Replace the saved connections by text that isn't a store; return what puts them back. */
  spoil(): () => void {
    const saved = readFileSync(this.auth);
    writeFileSync(this.auth, "not json", { mode: 0o600 });
    return () => writeFileSync(this.auth, saved, { mode: 0o600 });
  }

  records(): { kind: string; payload: Record<string, any> }[] {
    return this.text().split("\n").filter(Boolean).map((line) => JSON.parse(line));
  }

  text(): string {
    return readFileSync(this.log, "utf8");
  }

  /** The steps the log holds of `kind`, or all of them. */
  steps(kind: string | null = null): Record<string, any>[] {
    return this.records().flatMap((record) =>
      record.kind === "node_step" && (kind === null || record.payload["step"].kind === kind) ? [record.payload["step"]] : [],
    );
  }

  /** The connection each start recorded, as the name it requested and the name and id it found. */
  bound(): [string, string, string][] {
    return this.steps("llm_config").map(({ effective_llm_config: { connection, _connection } }) => [connection, _connection.name, _connection.id]);
  }
}
