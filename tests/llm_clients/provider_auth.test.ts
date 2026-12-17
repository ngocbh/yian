/**
 * `auth/index.ts`'s exports, the credential values, the store, `isAuthFailure`, `request`,
 * `AuthError`'s status, and `OpenAIAuth`'s sign-in flows, refresh and model catalogs; and the
 * scenarios of `auth_both_runtimes.ts`, on Bun and, with `YIAN_TEST_NODE`, built on Node.
 */

import { type ChildProcess, execFileSync, spawn, spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import net, { type AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { basename, dirname, join } from "node:path";
import { pathToFileURL } from "node:url";
import { inspect } from "node:util";

import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, spyOn, test } from "bun:test";

import { BUILTIN, ENTRIES, install } from "../../src/defaults.ts";
import { addNote } from "../../src/diagnostics.ts";
import { ProviderError } from "../../src/llm/errors.ts";
import { OPTIONAL_API_KEY_PROVIDERS, PROVIDER_API_KEY_ENV } from "../../src/llm_clients/api_key_env.ts";
import {
  ApiKeyCredentials,
  AuthError,
  ConnectionFault,
  type Credentials,
  HttpResponse,
  isAuthFailure,
  isUsableConnection,
  OAuthCredentials,
  SavedConnection,
} from "../../src/llm_clients/auth/common.ts";
import { request } from "../../src/llm_clients/auth/http.ts";
import { type AuthRequest, OpenAIAuth } from "../../src/llm_clients/auth/openai.ts";
import { refreshSaved, refreshSent, watchRefreshes } from "../../src/llm_clients/auth/refreshes.ts";
import { onRefreshes, REFRESH_LIMIT_MS } from "../../src/llm_clients/index.ts";
import {
  type ConnectionFields,
  ConnectionStore,
  type ConnectionStoreOptions,
  StorageError,
  type StoredConnection,
  listLoginFolders,
  makeLoginFolder,
  type RefreshWait,
  removeEndedLoginFolders,
  waitForRefreshes,
} from "../../src/llm_clients/auth/store.ts";
import { resolveModelConfig } from "../../src/llm_clients/connection.ts";
import { checkConnectionName, checkRequestedName } from "../../src/llm_clients/connection_settings.ts";
import { SUBSCRIPTION_ENDPOINT } from "../../src/llm_clients/endpoints.ts";
import { type FileLock, isLocked, lockFile, realScheduler, type Scheduler, USER_AGENT, virtualScheduler } from "../../src/platform.ts";
import { parseJson } from "../../src/typesys/json.ts";
import { SCENARIOS } from "./auth_both_runtimes.ts";
import { NO_ENV } from "../helpers/run_state_fixtures.ts";
import { realSyncs, skipSyncs } from "../helpers/syncs.ts";
import { testNode } from "../helpers/test_node.ts";

beforeAll(realSyncs);
afterAll(skipSyncs);

const PLATFORM_URL = pathToFileURL(join(import.meta.dirname, "..", "..", "src", "platform.ts")).href;
const AUTH_DIR = join(import.meta.dirname, "..", "..", "src", "llm_clients", "auth");
const COMMON_URL = pathToFileURL(join(AUTH_DIR, "common.ts")).href;
const STORE_URL = pathToFileURL(join(AUTH_DIR, "store.ts")).href;

/** Return the error `run` throws, failing the test if it throws none. */
function thrown(run: () => unknown): Error {
  try {
    run();
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected a throw");
}

/** Return the error `promise` rejects with, failing the test if it resolves. */
async function rejected(promise: Promise<unknown>): Promise<Error> {
  try {
    await promise;
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected a rejection");
}

test("auth/index.ts exports the auth package names", async () => {
  // The types (Credentials, SavedConnection) have no runtime value.
  const names = Object.keys(await import("../../src/llm_clients/auth/index.ts")).sort();
  expect(names).toEqual([
    "ApiKeyCredentials",
    "AuthError",
    "ConnectionFault",
    "ConnectionStore",
    "HttpResponse",
    "OAuthCredentials",
    "OpenAIAuth",
    "REFRESH_LIMIT_MS",
    "isAuthFailure",
    "isStorageError",
    "listLoginFolders",
    "makeLoginFolder",
    "onRefreshes",
    "removeEndedLoginFolders",
    "waitForRefreshes",
  ]);
});

describe("ApiKeyCredentials", () => {
  const refusedHeaders: [string, unknown][] = [
    ["Authorization", { Authorization: "do-not-echo" }],
    ["x-api-key", { "x-api-key": "do-not-echo" }],
    ["Content-Type", { "Content-Type": "do-not-echo" }],
    ["bad name", { "bad name": "do-not-echo" }],
    ["CRLF value", { X: "do-not-echo\r\nY: z" }],
    ["leading space", { X: " do-not-echo" }],
    ["empty value", { X: "" }],
    ["number value", { X: 1 }],
    ["case repeat", { "X-G": "do-not-echo", "x-g": "other" }],
    [
      "exact repeat",
      [
        ["X-G", "do-not-echo"],
        ["X-G", "other"],
      ],
    ],
    ["33 headers", Object.fromEntries(Array.from({ length: 33 }, (_, n) => [`X-${n}`, "v"]))],
    ["a string", "X-G"],
    ["number name", [[1, "do-not-echo"]]],
    ["symbol name", [[Symbol("X"), "do-not-echo"]]],
    ["three-item pair", [["X", "do-not-echo", "extra"]]],
    ["null", null],
  ];
  for (const [label, headers] of refusedHeaders) {
    test(`refuse headers that cannot be sent: ${label}`, () => {
      const error = thrown(() => new ApiKeyCredentials("k", headers));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).not.toContain("do-not-echo");
    });
  }

  test("refusal messages", () => {
    expect(thrown(() => new ApiKeyCredentials("k", "X-G")).message).toBe(
      "Invalid connection headers: give a mapping of name to value",
    );
    expect(
      thrown(
        () =>
          new ApiKeyCredentials("k", [
            ["X-G", "a"],
            ["X-G", "b"],
          ]),
      ).message,
    ).toBe("Invalid connection headers: a header name is given more than once");
    expect(thrown(() => new ApiKeyCredentials("k", { Authorization: "a" })).message).toBe(
      "Invalid connection headers: header Authorization is refused: yian sends the credential itself",
    );
    expect(thrown(() => new ApiKeyCredentials("k", [["X-A", undefined]])).message).toBe(
      "Invalid connection headers: header X-A value must be a string",
    );
    expect(thrown(() => new ApiKeyCredentials("k", new Map([["X-A", undefined]]))).message).toBe(
      "Invalid connection headers: header X-A value must be a string",
    );
  });

  test("the key must be visible text", () => {
    for (const key of ["", "has space", "ké", 1, null]) {
      const error = thrown(() => new ApiKeyCredentials(key));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe("Invalid API key credential");
    }
  });

  test("hold sorted immutable headers", () => {
    const credentials = new ApiKeyCredentials("k", { "X-B": "2", "X-A": "1" });
    expect(credentials.headers).toEqual([
      ["X-A", "1"],
      ["X-B", "2"],
    ]);
    const fromPairs = new ApiKeyCredentials("k", [
      ["X-B", "2"],
      ["X-A", "1"],
    ]);
    expect(fromPairs.apiKey).toBe(credentials.apiKey);
    expect(fromPairs.headers).toEqual(credentials.headers);
    expect(new ApiKeyCredentials("k").headers).toEqual([]);
    expect(new ApiKeyCredentials("k", { "OpenAI-Project": "p" }).headers).toEqual([["OpenAI-Project", "p"]]);
    expect(Object.isFrozen(credentials)).toBe(true);
    expect(Object.isFrozen(credentials.headers)).toBe(true);
    expect(credentials.headers.every((pair) => Object.isFrozen(pair))).toBe(true);
    expect(credentials.method).toBe("api_key");
  });

  test("a Map of headers is accepted and undefined record entries are skipped", () => {
    const credentials = new ApiKeyCredentials(
      "k",
      new Map([
        ["X-B", "2"],
        ["X-A", "1"],
      ]),
    );
    expect(credentials.headers).toEqual([
      ["X-A", "1"],
      ["X-B", "2"],
    ]);
    expect(new ApiKeyCredentials("k", { "X-A": "1", "X-B": undefined }).headers).toEqual([["X-A", "1"]]);
  });

  test("the key and header values never show", () => {
    const credentials = new ApiKeyCredentials("sk-secret-key", { "X-Gateway": "gw-secret" });
    for (const text of [JSON.stringify(credentials), String(credentials), inspect(credentials)]) {
      expect(text).not.toContain("sk-secret-key");
      expect(text).not.toContain("gw-secret");
    }
    expect(credentials.apiKey).toBe("sk-secret-key");
  });
});

describe("OAuthCredentials", () => {
  const fields = { accessToken: "access", refreshToken: "refresh", expiresAt: 1000, accountId: "acct" };

  test("keeps tokens and routing metadata", () => {
    const credentials = new OAuthCredentials({ ...fields, residency: "us" });
    expect(credentials.method).toBe("subscription");
    expect(credentials.accessToken).toBe("access");
    expect(credentials.refreshToken).toBe("refresh");
    expect(credentials.expiresAt).toBe(1000);
    expect(credentials.accountId).toBe("acct");
    expect(credentials.residency).toBe("us");
    expect(new OAuthCredentials(fields).residency).toBeNull();
    expect(new OAuthCredentials({ ...fields, expiresAt: Number.MAX_VALUE }).expiresAt).toBe(Number.MAX_VALUE);
    expect(Object.isFrozen(credentials)).toBe(true);
  });

  for (const [label, expiry] of [
    ["10n ** 1000n", 10n ** 1000n],
    ["NaN", Number.NaN],
    ["Infinity", Number.POSITIVE_INFINITY],
    ["true", true],
    ["0", 0],
  ] as const) {
    test(`invalid expiry is rejected without unhandled conversion errors: ${label}`, () => {
      const error = thrown(() => new OAuthCredentials({ ...fields, expiresAt: expiry }));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe("Invalid subscription credentials");
    });
  }

  test("tokens, account id and residency must be visible text", () => {
    for (const bad of [
      { accessToken: "" },
      { refreshToken: "has space" },
      { accountId: 1 },
      { residency: "" },
      { residency: "eú" },
    ]) {
      expect(thrown(() => new OAuthCredentials({ ...fields, ...bad })).message).toBe(
        "Invalid subscription credentials",
      );
    }
  });

  test("tokens never show", () => {
    const credentials = new OAuthCredentials({ ...fields, accessToken: "at-secret", refreshToken: "rt-secret" });
    for (const text of [JSON.stringify(credentials), String(credentials), inspect(credentials)]) {
      expect(text).not.toContain("at-secret");
      expect(text).not.toContain("rt-secret");
    }
  });
});

/** A provider error carrying an HTTP `status`, like the openai SDK's `APIStatusError`. */
class StatusError extends Error {
  readonly status: unknown;

  constructor(message: string, status: unknown) {
    super(message);
    this.status = status;
  }
}

/** A provider error carrying an HTTP `code`, like google-genai's `ClientError`. */
class CodeError extends Error {
  readonly code: unknown;

  constructor(message: string, code: unknown) {
    super(message);
    this.code = code;
  }
}

/** A 400 whose text can't be read. */
class UnreadableError extends StatusError {
  override toString(): string {
    throw new Error("no text");
  }
}

/** An error whose `status` getter throws. */
class RaisingStatus extends Error {
  get status(): number {
    throw new Error("no status");
  }
}

/** Return an error whose `cause` getter throws. */
function raisingCause(): Error {
  return Object.defineProperty(new Error("wrapper"), "cause", {
    get() {
      throw new Error("no cause");
    },
  });
}

/** Return two errors that are each other's `cause`. */
function cycle(): Error {
  const first = new Error("first");
  const second = new Error("second", { cause: first });
  first.cause = second;
  return first;
}

/** Return a `Proxy` of an `AuthError` whose `getPrototypeOf` trap throws, so `instanceof` throws. */
function prototypeTrap(): object {
  return new Proxy(new AuthError("no credentials"), {
    getPrototypeOf() {
      throw new Error("no prototype");
    },
  });
}

/** Return a 401 behind `depth` plain wrapping errors. */
function wrapped401(depth: number): Error {
  let error: Error = new StatusError("unauthorized", 401);
  for (let n = 0; n < depth; n += 1) error = new Error(`wrapper ${n}`, { cause: error });
  return error;
}

describe("isAuthFailure", () => {
  const rows: [string, unknown, boolean][] = [
    ["auth-error", new AuthError("Subscription credentials expired"), true],
    ["401", new StatusError("unauthorized", 401), true],
    ["403", new StatusError("forbidden", 403), true],
    ["400", new StatusError("bad request", 400), false],
    ["404", new StatusError("not found", 404), false],
    ["429", new StatusError("rate limited", 429), false],
    ["500", new StatusError("server error", 500), false],
    ["wrapped-401", new Error("wrapped", { cause: new StatusError("unauthorized", 401) }), true],
    ["code-401", new CodeError("unauthenticated", 401), true],
    ["wrapped-auth-error", new Error("model build", { cause: new AuthError("no credentials") }), true],
    ["400-api-key-invalid", new StatusError("API key not valid. reason: API_KEY_INVALID", 400), true],
    ["code-400-api-key-invalid", new CodeError("API key not valid. reason: API_KEY_INVALID", 400), true],
    ["400-other", new StatusError("invalid argument", 400), false],
    ["bool-status", new StatusError("unauthorized", true), false],
    ["value-error", new RangeError("bad value"), false],
    ["unreadable-text", new UnreadableError("unused", 400), false],
    ["raising-status", new RaisingStatus("unreadable status"), false],
    ["cause-cycle", cycle(), false],
    ["16th link", wrapped401(15), true],
    ["17th link", wrapped401(16), false],
    ["raising-cause", raisingCause(), false],
    ["throwing-instanceof", prototypeTrap(), false],
    ["provider-error-auth", new ProviderError("auth", "API key not valid", { status: 400 }), true],
    ["provider-error-bad-request", new ProviderError("bad_request", "invalid argument", { status: 400 }), false],
    // A content-filter 403 (OpenRouter's content-policy reply) is a refusal, not an auth failure.
    ["provider-error-refused-403", new ProviderError("refused", "flagged", { status: 403 }), false],
    // A 403 for a spent budget (OpenRouter's) is a quota error.
    ["provider-error-quota-403", new ProviderError("quota", "budget spent", { status: 403 }), false],
    ["wrapped-quota-403", new Error("wrapped", { cause: new ProviderError("quota", "spent", { status: 403 }) }), false],
    ["provider-error-permission-403", new ProviderError("permission", "forbidden", { status: 403 }), true],
    // One read from a stream or the run log has no status.
    ["provider-error-auth-no-status", new ProviderError("auth", "unauthorized"), true],
    ["provider-error-permission-no-status", new ProviderError("permission", "forbidden"), true],
    ["wrapped-permission-no-status", new Error("wrapped", { cause: new ProviderError("permission", "forbidden") }), true],
    ["not an object", "401", false],
    ["null", null, false],
  ];
  for (const [label, error, expected] of rows) {
    test(label, () => {
      expect(isAuthFailure(error)).toBe(expected);
    });
  }
});

describe("the test preload", () => {
  const seen: { authFile: string; home: string }[] = [];

  /** Check this test's store and home and the cleared variables; record the store and home. */
  function checkIsolated(): void {
    const authFile = process.env.YIAN_AUTH_FILE;
    const home = process.env.HOME;
    if (authFile === undefined || home === undefined) throw new Error("YIAN_AUTH_FILE and HOME must be set");
    expect(dirname(authFile).startsWith(tmpdir())).toBe(true);
    expect(fs.existsSync(authFile)).toBe(false);
    expect(new ConnectionStore().path).toBe(authFile);
    expect(new ConnectionStore(null, { env: NO_ENV }).path).toBe(authFile);
    expect(home.startsWith(tmpdir())).toBe(true);
    expect(fs.readdirSync(home)).toEqual([]);
    expect(process.env.XDG_CONFIG_HOME).toBeUndefined();
    const cleared = [...ENTRIES.map((each) => each.variable), "YIAN_DEFAULT_CONNECTION", "YIAN_DEFAULT_MODEL"];
    expect(cleared.filter((name) => process.env[name] !== undefined)).toEqual([]);
    expect(process.env.YIAN_PRELOAD_LEAK).toBeUndefined();
    for (const before of seen) {
      expect(dirname(authFile)).not.toBe(dirname(before.authFile));
      expect(home).not.toBe(before.home);
    }
    seen.push({ authFile, home });
  }

  test("gives a test an empty store at YIAN_AUTH_FILE, the default path also through NO_ENV, and an empty HOME", () => {
    checkIsolated();
    // The next test sees neither this variable nor this store.
    process.env.YIAN_PRELOAD_LEAK = "1";
  });

  test("gives the next test a fresh store and home and drops what the last one set", () => {
    checkIsolated();
  });
});

const ID_A = `c_${"a".repeat(32)}`;
const ID_B = `c_${"b".repeat(32)}`;
const NAME_RULE =
  "A connection name has 1 to 32 lowercase letters, digits and hyphens, and starts and ends with a letter or digit";
const RESERVED = "Connection names starting with env: are reserved for environment keys";

/** Return the permission bits of `path`. */
function mode(path: string): number {
  return fs.statSync(path).mode & 0o777;
}

/** The start of the names of the temporaries a store whose file is named `name` writes. */
function temporaryPrefix(name: string): string {
  return `.auth-${createHash("sha256").update(name).digest("hex").slice(0, 16)}-`;
}

/** Subscription credentials for `accountId`, the refresh token named after the access token. */
function oauthFor(accessToken: string, accountId = "acct"): OAuthCredentials {
  return new OAuthCredentials({ accessToken, refreshToken: `${accessToken}-refresh`, expiresAt: 9000, accountId });
}

describe("connection names", () => {
  test("connection names follow the pattern", () => {
    for (const name of ["a", "0", "work", "qwen-cn", "a--b", "w".repeat(32), "task-sk-1"]) {
      expect(checkConnectionName(name)).toBe(name);
    }
    const refused: unknown[] = [
      "w".repeat(33),
      "-a",
      "a-",
      "-",
      "Work",
      "a_b",
      "a.b",
      "a b",
      "a\n",
      "\x1b[31ma",
      "é",
      "",
      "env:X",
      "env:OPENAI_API_KEY",
      1,
      null,
      ["a"],
    ];
    for (const name of refused) {
      const error = thrown(() => checkConnectionName(name));
      expect(error).toBeInstanceOf(RangeError);
      // The name is never echoed, so no control character reaches a terminal or a log.
      expect(error.message).toBe(typeof name === "string" && name.startsWith("env:") ? RESERVED : NAME_RULE);
    }
  });

  test.each([
    ["an sk- key", "sk-ant-api03-lower"],
    ["an Azure key, 32 hex digits", "0123456789abcdef0123456789abcdef"],
    ["a key with a prefix", "my-0123456789abcdef0123"],
  ])("a name shaped like %s is refused without showing it", (_, name) => {
    for (const check of [checkConnectionName, checkRequestedName]) {
      const error = thrown(() => check(name));
      expect(error).toBeInstanceOf(RangeError);
      expect(error.message).toBe("A connection name can't look like an API key, or be or hold a key or a header value yian has; pick a short name of your own");
    }
  });
});

describe("requested connection names", () => {
  test("a run requests a saved name or an environment connection, and a refusal echoes nothing", () => {
    const requested = ["work", "env:OPENAI_API_KEY", "env:GEMINI_API_KEY", "env:AZURE_OPENAI_AD_TOKEN", "env:OLLAMA_BASE_URL"];
    for (const name of requested) expect(checkRequestedName(name)).toBe(name);
    const ENV_RULE =
      "An env: connection names a provider key variable, AZURE_OPENAI_AD_TOKEN, OLLAMA_BASE_URL or VLLM_BASE_URL";
    for (const name of ["Work", "", "a\x1b[31m", 3, null, "env:HOME", "env:", "env:openai_api_key", "env:sk-secret"]) {
      const error = thrown(() => checkRequestedName(name));
      expect(error).toBeInstanceOf(RangeError);
      expect(error.message).toBe(typeof name === "string" && name.startsWith("env:") ? ENV_RULE : NAME_RULE);
    }
  });
});

describe("ConnectionFault", () => {
  test("is an AuthError carrying its code, the requested name, the provider and both ids", () => {
    const missing = new ConnectionFault({
      code: "provider.connection_missing",
      connection: "work",
      provider: "openai",
      recordedId: ID_A,
    });
    expect(missing).toBeInstanceOf(AuthError);
    expect([missing.name, missing.code, missing.connection, missing.provider, missing.recordedId, missing.currentId])
      .toEqual(["ConnectionFault", "provider.connection_missing", "work", "openai", ID_A, null]);
    expect(missing.message).toBe(
      "connection 'work' this run uses is gone; put back the login file that held it (a login added again is another " +
        'connection), or rebind it to another connection',
    );
    const changed = new ConnectionFault({
      code: "provider.connection_changed",
      connection: "work-2",
      recordedId: ID_A,
      currentId: ID_B,
    });
    expect([changed.provider, changed.recordedId, changed.currentId]).toEqual([null, ID_A, ID_B]);
    expect(changed.message).toBe(
      "connection 'work-2' this run uses changed since the run bound it; put back the login file that held it (a login " +
        'added again is another connection), or rebind it to another connection',
    );
    const environment = new ConnectionFault({ code: "provider.connection_missing", connection: "env:OPENAI_API_KEY" });
    expect(environment.message).toBe(
      "connection 'env:OPENAI_API_KEY' this run uses is gone; set OPENAI_API_KEY and its endpoint as they were, or rebind " +
        'it to another connection',
    );
    const server = new ConnectionFault({ code: "provider.connection_missing", connection: "env:VLLM_BASE_URL" });
    expect(server.message).toBe(
      "connection 'env:VLLM_BASE_URL' this run uses is gone; set VLLM_BASE_URL as it was, or rebind " +
        'it to another connection',
    );
  });

  test("names the connection a rebound name stands for, and what puts that one back", () => {
    const of = (connection: string, standsFor: string) =>
      new ConnectionFault({ code: "provider.connection_missing", connection, standsFor });
    expect(of("work", "env:OPENAI_API_KEY").message).toBe(
      "connection 'work', which stands for 'env:OPENAI_API_KEY', is gone; set OPENAI_API_KEY and its endpoint as they were, " +
        'or rebind it to another connection',
    );
    expect(of("env:OPENAI_API_KEY", "work").message).toContain("which stands for 'work', is gone; put back the login file");
    expect([of("work", "work").standsFor, of("work", "work").message]).toEqual([null, expect.stringContaining("'work' this run uses is gone")]);
    // Saved by an older yian under a name like a key.
    const kept = of("work", "sk-proj-DO-NOT-ECHO");
    expect([kept.standsFor, kept.message]).toEqual([null, expect.not.stringContaining("DO-NOT-ECHO")]);
  });

  test("an agent's says the provider its flow writes, all else as it was", () => {
    const fields = { connection: "work", standsFor: "spare", provider: "openai", recordedId: ID_A, currentId: ID_B } as const;
    const code = "provider.connection_changed";
    for (const message of [undefined, "the host's own words"]) {
      const fault = new ConnectionFault({ code, ...fields, message });
      fault.cause = new Error("why");
      addNote(fault, () => "a host's note");
      expect([fault.writtenProvider, fault.ofAgent(null)]).toEqual([null, fault]);
      const written = fault.ofAgent("openai");
      expect(written).toMatchObject({ code, ...fields, memory: null, writtenProvider: "openai" });
      expect([written.message, written.stack, written.cause]).toEqual([fault.message, fault.stack, fault.cause]);
      // It is a copy: the same fault may stop another agent, whose provider another layer gives.
      addNote(written, () => "this agent's");
      expect([fault, written]).toMatchObject([{ writtenProvider: null, notes: ["a host's note"] }, { notes: ["a host's note", "this agent's"] }]);
      // As another message says it.
      expect(written.saying("in other words")).toMatchObject({ code, ...fields, writtenProvider: "openai" });
    }
  });

  test("refuses a name that isn't a connection's and an unknown code, echoing neither", () => {
    for (const connection of ["sk-proj-DO-NOT-ECHO", "env:HOME", "a\nb"]) {
      const error = thrown(() => new ConnectionFault({ code: "provider.connection_missing", connection }));
      expect(error).toBeInstanceOf(RangeError);
      expect(error.message).not.toContain("DO-NOT-ECHO");
      expect(error.message).not.toContain("HOME");
    }
    const code = "provider.auth" as never;
    expect(thrown(() => new ConnectionFault({ code, connection: "work" }))).toBeInstanceOf(RangeError);
  });
});

describe("SavedConnection", () => {
  /** An openai API-key connection `work`, `fields` over its fields. */
  const make = (fields: Record<string, unknown> = {}) =>
    new SavedConnection({
      name: "work",
      id: ID_A,
      provider: "openai",
      method: "api_key",
      endpoint: "https://api.openai.com/v1",
      model: "m",
      ...fields,
    });

  test("holds checked, nonsecret fields and is frozen", () => {
    const connection = make({ organization: "org-1", project: "proj-1", headerNames: ["X-B", "X-A"] });
    expect({ ...connection }).toEqual({
      name: "work",
      id: ID_A,
      provider: "openai",
      method: "api_key",
      endpoint: "https://api.openai.com/v1",
      organization: "org-1",
      project: "proj-1",
      apiVersion: null,
      headerNames: ["X-A", "X-B"],
      model: "m",
    });
    expect(Object.isFrozen(connection) && Object.isFrozen(connection.headerNames)).toBe(true);
    expect([make().organization, make().project, make().headerNames]).toEqual([null, null, []]);
    // A keyless connection may call plain http on another host; a secret goes only over https or to loopback.
    expect(make({ provider: "ollama", method: "none", endpoint: "http://gpu-box:11434" }).endpoint).toBe(
      "http://gpu-box:11434",
    );
    expect(make({ endpoint: "http://127.0.0.1:8000/v1" }).endpoint).toBe("http://127.0.0.1:8000/v1");
    expect(make({ method: "subscription", endpoint: SUBSCRIPTION_ENDPOINT }).endpoint).toBe(SUBSCRIPTION_ENDPOINT);
  });

  const refusals: [string, Record<string, unknown>][] = [
    ["a bad name", { name: "Work" }],
    ["an env: name", { name: "env:OPENAI_API_KEY" }],
    ["a version 1 id", { id: "a".repeat(32) }],
    ["an upper-case id", { id: ID_A.toUpperCase() }],
    ["an environment method", { method: "ad_token" }],
    ["no endpoint", { endpoint: null }],
    ["an empty model", { model: "" }],
    ["plain http to another host for a key", { endpoint: "http://gateway.example/v1" }],
    ["plain http to another host for a subscription", { method: "subscription", endpoint: "http://chat.example/" }],
  ];
  // A subscription's tokens go only to ChatGPT's endpoint, spelled exactly.
  for (const endpoint of [
    "https://evil.example/codex",
    "https://chatgpt.com.evil.com/backend-api/codex",
    "https://chatgpt.com/backend-api/codex/",
    "HTTPS://chatgpt.com/backend-api/codex",
    "http://localhost:1455/backend-api/codex",
    "https://api.openai.com/v1",
  ]) {
    refusals.push([`a subscription to ${endpoint}`, { method: "subscription", endpoint }]);
  }
  for (const [label, fields] of refusals) {
    test(`refuses ${label}`, () => {
      expect(thrown(() => make(fields))).toBeInstanceOf(AuthError);
    });
  }

  const signedIn = { method: "subscription", endpoint: SUBSCRIPTION_ENDPOINT };
  const onlyOpenAI = "organization and project are only for an openai API-key login";
  const onlyKeys = "Connection headers are only for an API-key login";
  const settings: [string, Record<string, unknown>, string][] = [
    ["an organization beside a subscription", { ...signedIn, organization: "org-1" }, onlyOpenAI],
    ["a project of another provider", { provider: "anthropic", project: "proj-1" }, onlyOpenAI],
    ["headers beside a subscription", { ...signedIn, headerNames: ["X-A"] }, onlyKeys],
    ["headers without a credential", { provider: "vllm", method: "none", headerNames: ["X-A"] }, onlyKeys],
    ["ollama's headers", { provider: "ollama", headerNames: ["X-A"] }, "Connection headers are not sent to provider ollama"],
    [
      "an organization with a space",
      { organization: "has space" },
      "Invalid connection: organization must be non-empty visible ASCII, without spaces",
    ],
    [
      "a header yian sends itself",
      { headerNames: ["Authorization"] },
      "Invalid connection: header Authorization is refused: yian sends the credential itself",
    ],
    [
      "a header for the project",
      { headerNames: ["OpenAI-Project"] },
      "Invalid connection: header OpenAI-Project is refused: save the id as the login's organization or project",
    ],
    [
      "a header twice, in two cases",
      { headerNames: ["X-A", "x-a"] },
      "Invalid connection: a header name is given more than once (names ignore case)",
    ],
    [
      "33 headers",
      { headerNames: Array.from({ length: 33 }, (_, n) => `X-${n}`) },
      "Invalid connection: headers must have at most 32 headers",
    ],
    ["header names that aren't a list", { headerNames: "X-A" }, "Invalid connection"],
  ];
  for (const [label, fields, message] of settings) {
    test(`refuses ${label}, saying why`, () => {
      const error = thrown(() => make(fields));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe(message);
    });
  }

  /** An Azure connection, `fields` over its fields. */
  const azure = (fields: Record<string, unknown> = {}) =>
    make({ provider: "azure", endpoint: "https://res.openai.azure.com/", model: "dep", ...fields });

  test("an Azure connection holds the API version it is saved with, or none", () => {
    for (const version of ["2025-03-01-preview", "2024-10-21", "preview", "latest", "v1", "a_b.c", "v".repeat(64), "v0123456789abcde"]) {
      expect(azure({ apiVersion: version }).apiVersion).toBe(version);
    }
    expect([azure().apiVersion, azure({ apiVersion: null }).apiVersion]).toEqual([null, null]);
  });

  const FORM = "Invalid connection: the API version must be 1 to 64 letters, digits, dots, hyphens and underscores";
  const KEY_SHAPED = "Invalid connection: the API version can't look like an API key";
  const versions: [string, unknown, string][] = [
    ["empty", "", FORM],
    ["with a space", "2025 03", FORM],
    ["with a query's characters", "2025-03-01&key=x", FORM],
    ["with a question mark", "2025?x", FORM],
    ["with a fragment", "2025#x", FORM],
    ["with a slash", "v1/../x", FORM],
    ["with an escape", "2025%26x", FORM],
    ["with a line break", "2025\nx", FORM],
    ["of 65 characters", "v".repeat(65), FORM],
    ["that isn't text", 2025, FORM],
    ["shaped like a key", "sk-proj-abc", KEY_SHAPED],
    ["of 32 hex digits", "0123456789abcdef0123456789abcdef", KEY_SHAPED],
    ["holding 32 hex digits", "v0123456789abcdef0123456789abcdef", KEY_SHAPED],
    ["holding 16 hex digits in a row", "2025-0123456789ABCDEF", KEY_SHAPED],
  ];
  for (const [label, apiVersion, message] of versions) {
    test(`refuses an API version ${label}, without echoing it`, () => {
      const error = thrown(() => azure({ apiVersion }));
      expect([error.constructor, error.message]).toEqual([AuthError, message]);
    });
  }

  test("refuses an API version on another provider's connection", () => {
    for (const fields of [{}, { provider: "anthropic", endpoint: "https://api.anthropic.com" }]) {
      const error = thrown(() => make({ ...fields, apiVersion: "2025-03-01-preview" }));
      expect([error.constructor, error.message]).toEqual([AuthError, "an API version is only for an azure login"]);
    }
  });

  test("an endpoint with userinfo, a query or a fragment is refused for every method, without echoing it", () => {
    const endpoints = [
      "https://user:do-not-echo@host.example/v1",
      "http://user:do-not-echo@localhost:11434",
      "https://host.example/v1?key=do-not-echo",
      "https://host.example/v1#do-not-echo",
    ];
    for (const [provider, method] of [
      ["openai", "api_key"],
      ["openai", "subscription"],
      ["ollama", "none"],
      ["vllm", "none"],
    ]) {
      for (const endpoint of endpoints) {
        const error = thrown(() => make({ provider, method, endpoint }));
        expect(error).toBeInstanceOf(AuthError);
        expect(error.message).not.toContain("do-not-echo");
      }
    }
  });
});

describe("isUsableConnection", () => {
  test("a connection is usable when its provider can run it", () => {
    const usable = (fields: Record<string, unknown>) =>
      isUsableConnection(
        new SavedConnection({ name: "c", id: ID_A, endpoint: "https://e.example/", model: "m", ...fields } as never),
      );
    for (const provider of Object.keys(PROVIDER_API_KEY_ENV)) {
      const keyless = PROVIDER_API_KEY_ENV[provider] === null || OPTIONAL_API_KEY_PROVIDERS.has(provider);
      expect([provider, usable({ provider, method: "none" })]).toEqual([provider, keyless]);
    }
    expect(usable({ provider: "openai", method: "subscription", endpoint: SUBSCRIPTION_ENDPOINT })).toBe(true);
    expect(usable({ provider: "anthropic", method: "subscription", endpoint: SUBSCRIPTION_ENDPOINT })).toBe(false);
    expect(usable({ provider: "ollama", method: "api_key" })).toBe(false);
    expect(usable({ provider: "not-a-provider", method: "api_key" })).toBe(false);
    // Azure's resource endpoint must also pass validateBaseUrl, which takes only a lowercase scheme.
    expect(usable({ provider: "azure", method: "api_key", endpoint: "https://r.openai.azure.com/" })).toBe(true);
    expect(usable({ provider: "azure", method: "api_key", endpoint: "HTTPS://r.openai.azure.com/" })).toBe(false);
  });
});

describe("ConnectionStore", () => {
  let tmp: string;
  let file: string;

  beforeEach(() => {
    tmp = fs.mkdtempSync(join(tmpdir(), "yian-connections-"));
    file = join(tmp, "auth", "auth.json");
  });

  afterEach(() => {
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  /** Write `contents` as the store: its folder 0700, the file 0600. */
  function writeRaw(contents: string | Uint8Array): void {
    fs.mkdirSync(dirname(file), { recursive: true, mode: 0o700 });
    fs.writeFileSync(file, contents, { mode: 0o600 });
  }

  /** The store's default and provider defaults. */
  function pointers(store: ConnectionStore): [string | null, Readonly<Record<string, string>>] {
    const state = store.read();
    return [state.default, state.providerDefaults];
  }

  /** An openai API key with one header. */
  const openaiKey = (key = "sk-work", team = "team-secret"): ConnectionFields => ({
    provider: "openai",
    credentials: new ApiKeyCredentials(key, { "X-Team": team }),
    model: "gpt",
  });
  /** An openai subscription. */
  const subscription = (accessToken = "at-secret", accountId = "acct"): ConnectionFields => ({
    provider: "openai",
    credentials: oauthFor(accessToken, accountId),
    model: "gpt",
  });
  /** The error a malformed store reports. */
  const damagedMessage = () =>
    `Credential storage at ${file} is malformed; restore it, or remove it with ` +
    `\`yian connection remove --all --auth-file ${file}\` and sign in again with ` +
    `\`yian connection add NAME --auth-file ${file}\``;

  const EXAMPLE =
    '{"connections": {"me": {"credentials": {"access_token": "at-secret", "account_id": "acct", "expires_at": ' +
    '1767225600, "refresh_token": "rt-secret"}, "endpoint": "https://chatgpt.com/backend-api/codex", "id": ' +
    `"${ID_A}", "method": "subscription", "model": "gpt-5.5", "provider": "openai"}, "work": {"credentials": ` +
    '{"api_key": "sk-work", "headers": {"X-Team": "team-secret"}}, "endpoint": "https://api.openai.com/v1", ' +
    `"id": "${ID_B}", "method": "api_key", "model": "gpt-5.5", "organization": "org-123", "provider": "openai"}}, ` +
    '"default": "work", "default_embedding": "openai/text-embedding-3-small", "provider_defaults": {"openai": ' +
    '"work"}, "version": 2}\n';

  test("the design's example reads and is written back byte for byte", async () => {
    writeRaw(EXAMPLE);
    const store = new ConnectionStore(file);
    const state = store.read();
    expect(state.connections.map((item) => [item.name, item.id, item.method, item.headerNames])).toEqual([
      ["me", ID_A, "subscription", []],
      ["work", ID_B, "api_key", ["X-Team"]],
    ]);
    expect([state.default, state.providerDefaults, state.defaultEmbedding]).toEqual([
      "work",
      { openai: "work" },
      "openai/text-embedding-3-small",
    ]);
    await store.setDefault("work");
    expect(fs.readFileSync(file, "utf8")).toBe(EXAMPLE);
  });

  test("optional keys are written only when set, and the endpoint defaults to the provider's", async () => {
    const store = new ConnectionStore(file);
    await store.add("me", subscription());
    await store.add("box", { provider: "ollama", credentials: null, model: "llama3" });
    await store.setDefault("me");
    const text = fs.readFileSync(file, "utf8");
    for (const key of ["organization", "project", "residency", "default_embedding", "headers"]) {
      expect(text).not.toContain(key);
    }
    expect(store.get("box")?.endpoint).toBe("http://localhost:11434");
    expect(store.get("me")?.endpoint).toBe("https://chatgpt.com/backend-api/codex");
    expect(text).toContain('"credentials": null');
  });

  /** An Azure API key's connection, `apiVersion` its API version unless it is null. */
  const azureKey = (apiVersion: string | null = "2025-03-01-preview", key = "azure-key-1"): ConnectionFields => ({
    provider: "azure",
    credentials: new ApiKeyCredentials(key, { "X-Team": "team-value" }),
    model: "dep",
    endpoint: "https://res.openai.azure.com/",
    ...(apiVersion === null ? {} : { apiVersion }),
  });

  test("an Azure connection's API version is written only when set, and read back", async () => {
    const store = new ConnectionStore(file);
    await store.add("az", azureKey());
    await store.add("old", azureKey(null, "azure-key-2"));
    const value = JSON.parse(fs.readFileSync(file, "utf8"));
    expect([value.version, value.connections.az.api_version]).toEqual([2, "2025-03-01-preview"]);
    expect(Object.hasOwn(value.connections.old, "api_version")).toBe(false);
    const read = new ConnectionStore(file).read().connections;
    expect(read.map(({ name, apiVersion }) => [name, apiVersion])).toEqual([
      ["az", "2025-03-01-preview"],
      ["old", null],
    ]);
  });

  test("another API version, or one saved where there was none, keeps the id", async () => {
    const store = new ConnectionStore(file);
    const { connection } = await store.add("az", azureKey(null));
    for (const version of ["2025-03-01-preview", "2024-10-21"]) {
      const replaced = await store.add("az", azureKey(version));
      expect([replaced.connection.id, replaced.keptId, replaced.keyChanged]).toEqual([connection.id, true, false]);
      expect(store.get("az")?.apiVersion).toBe(version);
    }
    expect((await store.add("az", azureKey(null))).connection).toEqual(connection);
  });

  test("an API version that is or holds a key or a header value yian has is refused, as list would show it", async () => {
    const env = (name: string) => (name === "XAI_API_KEY" ? "envkey-secret" : undefined);
    const store = new ConnectionStore(file, { env });
    await store.add("work", { provider: "vllm", credentials: new ApiKeyCredentials("savedkey-secret"), model: "m", endpoint: "https://gpu.example/v1" });
    const refused = "An API version can't be or hold an API key or a header value yian has, as list shows it";
    for (const apiVersion of ["2025-savedkey-secret", "envkey-secret", "azure-key-1", "team-value"]) {
      const error = await rejected(store.add("az", azureKey(apiVersion)));
      expect([error.constructor, error.message]).toEqual([AuthError, refused]);
    }
    expect(store.get("az")).toBeNull();
  });

  test("a key or a header value saved after an API version that holds it is refused, as for names and endpoints", async () => {
    const store = new ConnectionStore(file);
    // Hex digits a version holds are refused as it is saved.
    const hex = await rejected(store.add("az", azureKey("v0123456789abcdef0123456789abcdef")));
    expect(hex.message).toBe("Invalid connection: the API version can't look like an API key");
    await store.add("az", azureKey("v-private-later-key"));
    const before = fs.readFileSync(file);
    const refused =
      "Another connection's API version is or holds this API key or a header value of it, as list shows it; change that one first";
    for (const credentials of [
      new ApiKeyCredentials("private-later-key"),
      new ApiKeyCredentials("azure-key-2", { "X-Team": "private-later-key" }),
    ]) {
      const fields = { provider: "azure", credentials, model: "dep", endpoint: "https://s.openai.azure.com/" };
      const error = await rejected(store.add("az2", fields));
      expect([error.constructor, error.message]).toEqual([AuthError, refused]);
    }
    expect(fs.readFileSync(file)).toEqual(before);
    // A key the version doesn't hold is saved.
    await store.add("az2", { provider: "azure", credentials: new ApiKeyCredentials("private-other-key"), model: "dep", endpoint: "https://s.openai.azure.com/" });
    expect(store.get("az2")?.apiVersion).toBeNull();
  });

  const WORK = {
    credentials: { api_key: "do-not-echo" },
    endpoint: "https://api.openai.com/v1",
    id: ID_A,
    method: "api_key",
    model: "m",
    provider: "openai",
  };
  /** A store holding `WORK` as `work`: `top` over the store's keys, `entry` over the connection's. */
  const v2 = (top: Record<string, unknown> = {}, entry: Record<string, unknown> = {}) =>
    JSON.stringify({
      connections: { work: { ...WORK, ...entry } },
      default: "work",
      provider_defaults: { openai: "work" },
      version: 2,
      ...top,
    });
  const oauthEntry = { access_token: "do-not-echo", account_id: "acct", expires_at: 9000, refresh_token: "r" };
  /** A subscription at `endpoint`, its credentials `credentials`. */
  const signedIn = (endpoint: string, credentials: Record<string, unknown> = oauthEntry) => ({
    method: "subscription",
    endpoint,
    credentials,
  });
  /** A store holding an Azure connection `work` whose stored `api_version` is `version`. */
  const azureEntry = (version: unknown) =>
    v2(
      { provider_defaults: { azure: "work" } },
      { provider: "azure", endpoint: "https://res.openai.azure.com/", api_version: version },
    );

  test("a stored API version reads", () => {
    writeRaw(azureEntry("2025-03-01-preview"));
    expect(new ConnectionStore(file).get("work")?.apiVersion).toBe("2025-03-01-preview");
  });

  /** A store whose key `do-not-echo` is saved with `headers`. */
  const withHeaders = (headers: unknown) => v2({}, { credentials: { api_key: "do-not-echo", headers } });
  const malformed: [string, string | Uint8Array][] = [
    ["not JSON", "{"],
    ["a list", "[]"],
    ["bytes that aren't UTF-8", Buffer.from(v2({ default_embedding: "\xff" }), "latin1")],
    ["a repeated key", v2().replace('"version":2', '"version":2,"version":2')],
    ["a key under another method", v2({}, { method: "none" })],
    ["no key", v2({}, { credentials: null })],
    ["a list of headers", withHeaders([["X", "do-not-echo"]])],
    ["empty headers", withHeaders({})],
    ["a header value that isn't text", withHeaders({ X: 1 })],
    ["a header yian sends itself", withHeaders({ Authorization: "do-not-echo" })],
    ["a header for the project", withHeaders({ "OpenAI-Project": "do-not-echo" })],
    ["a line break in a header value", withHeaders({ X: "do-not-echo\n" })],
    ["a header twice, in two cases", withHeaders({ X: "do-not-echo", x: "v" })],
    ["an organization that isn't text", v2({}, { organization: ["do-not-echo"] })],
    ["an empty organization", v2({}, { organization: "" })],
    ["a project with a space", v2({}, { project: "do not echo" })],
    ["an unknown subscription key of another form", v2({}, signedIn(SUBSCRIPTION_ENDPOINT, { ...oauthEntry, Extra: "do-not-echo" }))],
    [
      "a subscription without its account",
      v2({}, signedIn(SUBSCRIPTION_ENDPOINT, { ...oauthEntry, account_id: undefined })),
    ],
    ["an unknown key of another form", v2({ "Secret-Key": "do-not-echo" })],
    ["an unknown connection key of another form", v2({}, { "x-secret": "do-not-echo" })],
    ["an unknown key named as yian names one beside one of another form", v2({ secret: "do-not-echo" }, { _secret: 1 })],
    ["an unknown credential key of another form", v2({}, { credentials: { api_key: "k", "extra key": "do-not-echo" } })],
    ["an unknown method's credentials", v2({}, { method: "device_code" })],
    // A newer yian's file still holds connections this yian can read, or a version that says it can't.
    ["version 3 without its connections", JSON.stringify({ version: 3, logins: ["do-not-echo"] })],
    ["version 3 whose connections aren't a mapping", v2({ version: 3, connections: 5 })],
    ["an unknown key beside an id that isn't text", v2({ extra: "do-not-echo" }, { id: 5 })],
    ["an unknown connection key beside a missing endpoint", v2({}, { region: "do-not-echo", endpoint: undefined })],
    [
      "an unknown key beside a repeated id",
      JSON.stringify({ connections: { copy: WORK, work: WORK }, default: "work", extra: 1, provider_defaults: { openai: "work" }, version: 2 }),
    ],
    ["an unknown key beside a default that names no connection", v2({ default: "ghost", extra: 1 })],
    ["an unknown credential key beside a key that isn't text", v2({}, { credentials: { api_key: 5, extra: "do-not-echo" } })],
    ["a method named as an object's own", v2({}, { method: "constructor" })],
    ["an unknown key beside a method named as an object's prototype", v2({ extra: 1 }, { method: "__proto__" })],
    ["a version 1 id", v2({}, { id: "a".repeat(32) })],
    ["an upper-case id", v2({}, { id: ID_A.toUpperCase() })],
    ["a short id", v2({}, { id: ID_A.slice(0, -1) })],
    ["a repeated id", v2({ connections: { other: WORK, work: WORK } })],
    ["a dangling default", v2({ default: "gone" })],
    ["a dangling provider default", v2({ provider_defaults: { openai: "gone" } })],
    ["a provider default of another provider", v2({ provider_defaults: { anthropic: "work" } })],
    ["an env: connection", v2({ connections: { "env:OPENAI_API_KEY": WORK }, default: null, provider_defaults: {} })],
    ["a bad name", v2({ connections: { Work: WORK }, default: null, provider_defaults: {} })],
    ["no default", v2({ default: undefined })],
    ["a null organization", v2({}, { organization: null })],
    ["a null residency", v2({}, signedIn(SUBSCRIPTION_ENDPOINT, { ...oauthEntry, residency: null }))],
    ["a subscription elsewhere", v2({}, signedIn("https://evil.example/codex"))],
    ["userinfo in the endpoint", v2({}, { endpoint: "https://user:do-not-echo@api.example/v1" })],
    ["a query in the endpoint", v2({}, { endpoint: "https://api.example/v1?key=do-not-echo" })],
    ["plain http to another host for a key", v2({}, { endpoint: "http://api.example/v1" })],
    ["an environment method", v2({}, { method: "ad_token" })],
    ["version 2.0", v2().replace('"version":2', '"version":2.0')],
    ["a default embedding that isn't text", v2({ default_embedding: 1 })],
    ["an API version on an openai entry", v2({}, { api_version: "2025-03-01-preview" })],
    ["a null API version", azureEntry(null)],
    ["an API version with a query's characters", azureEntry("2025&do-not-echo")],
    ["an API version shaped like a key", azureEntry("sk-do-not-echo")],
    ["an API version holding 16 hex digits in a row", azureEntry("v-0123456789abcdef")],
  ];
  // What a newer yian may write: a later version, or keys named as yian names its own.
  const newer: [string, string][] = [
    ["version 3", v2({ version: 3 })],
    ["version 3 beside a key of another form", v2({ version: 3, "Other-Key": "do-not-echo" })],
    ["an unknown key", v2({ secret: "do-not-echo" })],
    ["an unknown connection key", v2({}, { secret: "do-not-echo" })],
    ["stored header names", v2({}, { header_names: ["X-Team"] })],
    ["an unknown credential key", v2({}, { credentials: { api_key: "k", extra: "do-not-echo" } })],
    ["an unknown subscription key", v2({}, signedIn(SUBSCRIPTION_ENDPOINT, { ...oauthEntry, extra: "do-not-echo" }))],
  ];
  for (const [label, contents] of newer) {
    test(`a store a newer yian wrote says so, isn't damaged, and is never written: ${label}`, async () => {
      writeRaw(contents);
      const store = new ConnectionStore(file);
      const message = `Credential storage at ${file} was written by a newer yian; update yian to use it`;
      for (const error of [thrown(() => store.read()), await rejected(store.add("other", { provider: "openai", credentials: new ApiKeyCredentials("sk-other"), model: "m" }))]) {
        expect(error).toBeInstanceOf(StorageError);
        const { damaged, retryable } = error as StorageError;
        expect([error.message, damaged, retryable, error.cause]).toEqual([message, false, false, undefined]);
      }
      expect(fs.readFileSync(file, "utf8")).toBe(contents);
    });
  }

  for (const [label, contents] of malformed) {
    test(`a malformed store is refused without echoing it: ${label}`, () => {
      writeRaw(contents);
      const error = thrown(() => new ConnectionStore(file).read());
      expect(error).toBeInstanceOf(StorageError);
      const { damaged, retryable } = error as StorageError;
      expect([error.message, damaged, retryable, error.cause]).toEqual([damagedMessage(), true, false, undefined]);
      // A run failure shows this name as its cause.
      expect(error.name).toBe("AuthError");
    });
  }

  test("a version 1 store is refused with the way to sign in again, and delete clears it", async () => {
    writeRaw(
      JSON.stringify({
        version: 1,
        default_provider: "openai",
        providers: {
          openai: { method: "api_key", model: "m", credential_id: "c".repeat(32), credentials: { api_key: "sk-v1" } },
        },
      }),
    );
    const message =
      `Credential storage at ${file} holds version 1 logins, which this yian can't read; remove it with ` +
      `\`yian connection remove --all --auth-file ${file}\` and sign in again with ` +
      `\`yian connection add NAME --auth-file ${file}\``;
    const store = new ConnectionStore(file);
    const error = thrown(() => store.read());
    expect(error).toBeInstanceOf(StorageError);
    expect([error.message, (error as StorageError).damaged, (error as StorageError).retryable]).toEqual([
      message,
      true,
      false,
    ]);
    expect((await rejected(store.add("work", openaiKey()))).message).toBe(message);
    await store.delete();
    expect(store.read().connections).toEqual([]);
  });

  const base = { provider: "openai", model: "gpt", organization: "org-1", project: "proj-1" };
  /** An API key with the header `X-Team: t1`, or `headers`. */
  const key = (apiKey: string, headers: Record<string, string> = { "X-Team": "t1" }) =>
    new ApiKeyCredentials(apiKey, headers);
  const first = { ...base, credentials: key("sk-1") };
  const at = (endpoint: string) => ({ ...first, endpoint });
  const idRows: [string, ConnectionFields, ConnectionFields, "kept" | "rotated" | "new"][] = [
    ["another model", first, { ...first, model: "gpt-2" }, "kept"],
    ["a rotated key", first, { ...base, credentials: key("sk-2") }, "rotated"],
    ["a rotated header value", first, { ...base, credentials: key("sk-1", { "X-Team": "t2" }) }, "rotated"],
    ["another endpoint", first, { ...first, endpoint: "https://gateway.example/v1" }, "new"],
    ["another path at the endpoint", first, { ...first, endpoint: "https://api.openai.com/v1/v1" }, "new"],
    ["another port at the endpoint", first, { ...first, endpoint: "https://api.openai.com:8443/v1" }, "new"],
    ["the endpoint's path in another case", first, { ...first, endpoint: "https://api.openai.com/V1" }, "new"],
    ["an inner // in the endpoint's path", at("https://gw.example/a/b"), at("https://gw.example/a//b"), "new"],
    ["an inner // that ends the path once .. is read", at("https://gw.example/a"), at("https://gw.example/a//b/.."), "new"],
    ["https instead of http", at("http://127.0.0.1/v1"), at("https://127.0.0.1/v1"), "new"],
    [
      "an azure suffix that shows only once .. is read",
      { provider: "azure", credentials: key("sk-1"), model: "d", endpoint: "https://gw.example/team-a" },
      { provider: "azure", credentials: key("sk-1"), model: "d", endpoint: "https://gw.example/team-a/openai/v1/../v1" },
      "new",
    ],
    ["another organization", first, { ...first, organization: "org-2" }, "new"],
    ["another project", first, { ...first, project: "proj-2" }, "new"],
    ["other header names", first, { ...base, credentials: key("sk-1", { "X-Other": "t1" }) }, "new"],
    [
      "another method",
      { provider: "vllm", credentials: key("sk-1"), model: "m" },
      { provider: "vllm", credentials: null, model: "m" },
      "new",
    ],
    ["a sign-in to the same account", subscription("at-1"), subscription("at-2"), "kept"],
    ["a sign-in to another account", subscription("at-1"), subscription("at-2", "other"), "new"],
  ];
  for (const [label, before, after, expected] of idRows) {
    test(`adding again with ${label} ${expected === "new" ? "mints a new id" : "keeps the id"}`, async () => {
      const store = new ConnectionStore(file);
      const added = await store.add("work", before);
      expect([added.keptId, added.keyChanged]).toEqual([false, false]);
      const replaced = await store.add("work", after);
      expect(replaced.connection.id === added.connection.id).toBe(expected !== "new");
      expect([replaced.keptId, replaced.keyChanged]).toEqual([expected !== "new", expected === "rotated"]);
      expect(replaced.connection.id).toMatch(/^c_[0-9a-f]{32}$/);
      expect(store.get("work")).toEqual(replaced.connection);
    });
  }

  const spellings = [
    "https://gateway.example/v1",
    "https://gateway.example/v1/",
    "https://gateway.example/v1//",
    "https://gateway.example:443/v1",
    "HTTPS://Gateway.Example/v1",
  ];
  for (const endpoint of spellings) {
    test(`the same endpoint written ${endpoint} keeps the id, and the endpoint as it was first written`, async () => {
      const store = new ConnectionStore(file);
      const first = { ...openaiKey(), endpoint: "https://gateway.example/v1" };
      const { connection } = await store.add("work", first);
      const replaced = await store.add("work", { ...openaiKey("sk-2"), endpoint });
      expect(replaced).toEqual({ connection, replaced: connection, keptId: true, keyChanged: true });
      // And the other way round.
      const written = (await store.add("other", { ...first, endpoint })).connection;
      expect(written.endpoint).toBe(endpoint);
      expect((await store.add("other", first)).connection).toEqual(written);
    });
  }

  // Calls to Azure drop these suffixes (`azureResourceEndpoint`); another provider's path is what it says.
  test.each(["/openai/v1", "/openai/v1/", "/openai", ":443/openai/v1"])(
    "an azure endpoint written with %s keeps the id; another provider's mints one",
    async (suffix) => {
      const store = new ConnectionStore(file);
      const azure = { provider: "azure", credentials: key("sk-1"), model: "d", endpoint: "https://r.openai.azure.com" };
      const { connection } = await store.add("box", azure);
      const again = await store.add("box", { ...azure, endpoint: `https://r.openai.azure.com${suffix}` });
      expect(again).toEqual({ connection, replaced: connection, keptId: true, keyChanged: false });
      const gateway = { ...openaiKey(), endpoint: "https://gateway.example" };
      await store.add("work", gateway);
      const other = await store.add("work", { ...gateway, endpoint: `https://gateway.example${suffix}` });
      expect(other.keptId).toBe(false);
    },
  );

  test("add refuses to replace another provider's connection, writing nothing", async () => {
    const store = new ConnectionStore(file);
    const { connection, replaced } = await store.add("work", openaiKey());
    expect(replaced).toBeNull();
    expect((await store.add("work", subscription())).replaced).toEqual(connection);
    const before = fs.readFileSync(file);
    const claude = { provider: "anthropic", credentials: new ApiKeyCredentials("sk-ant"), model: "c" };
    for (const options of [{}, { makeDefault: true }]) {
      const error = await rejected(store.add("work", claude, options));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe(
        "'work' is a connection of openai; remove it first, or save this one under another name",
      );
    }
    expect(fs.readFileSync(file)).toEqual(before);
  });

  test("a name removed and added again under another provider is a new connection, with a new id", async () => {
    const store = new ConnectionStore(file);
    const { connection: first } = await store.add("work", openaiKey());
    await store.remove("work");
    const claude = { provider: "anthropic", credentials: new ApiKeyCredentials("sk-ant"), model: "c" };
    const { connection, replaced, keptId } = await store.add("work", claude);
    expect([replaced, keptId, connection.provider]).toEqual([null, false, "anthropic"]);
    expect(connection.id).toMatch(/^c_[0-9a-f]{32}$/);
    expect(connection.id).not.toBe(first.id);
    expect(pointers(store)).toEqual(["work", { anthropic: "work" }]);
  });

  test("a provider's first connection is its default, the first of all the store's, and makeDefault both", async () => {
    const store = new ConnectionStore(file);
    await store.add("work", openaiKey());
    await store.add("me", subscription());
    await store.add("claude", { provider: "anthropic", credentials: new ApiKeyCredentials("sk-ant"), model: "c" });
    expect(pointers(store)).toEqual(["work", { openai: "work", anthropic: "claude" }]);
    await store.add("me", subscription(), { makeDefault: true });
    expect(pointers(store)).toEqual(["me", { openai: "me", anthropic: "claude" }]);
  });

  test("remove clears the pointers that named the connection and says which, never promoting another", async () => {
    const store = new ConnectionStore(file);
    const work = await store.add("work", openaiKey());
    await store.add("me", subscription());
    expect(await store.remove("work")).toEqual({ connection: work.connection, default: true, providerDefault: true });
    expect(pointers(store)).toEqual([null, {}]);
    expect(store.list().map((item) => item.name)).toEqual(["me"]);
    expect(fs.readFileSync(file, "utf8")).not.toContain("sk-work");
    expect(await store.remove("me")).toMatchObject({ default: false, providerDefault: false });
    // Added back, it is another connection.
    expect((await store.add("work", openaiKey())).connection.id).not.toBe(work.connection.id);
  });

  test("rename keeps the id and moves the pointers, and refuses a name in use", async () => {
    const store = new ConnectionStore(file);
    const work = await store.add("work", openaiKey());
    await store.add("me", subscription());
    const renamed = await store.rename("work", "team");
    expect([renamed.name, renamed.id]).toEqual(["team", work.connection.id]);
    expect(pointers(store)).toEqual(["team", { openai: "team" }]);
    expect(store.get("work")).toBeNull();
    const refusals = {
      me: "There is already a connection 'me'; remove it or pick another name",
      // Removing that one would lose the login.
      team: "The connection 'team' already has that name",
    };
    for (const [target, message] of Object.entries(refusals)) {
      const error = await rejected(store.rename("team", target));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe(message);
    }
    expect(store.get("team")).toEqual(renamed);
  });

  test("a name that is or holds the connection's own key is refused, in add and rename, without showing it", async () => {
    const store = new ConnectionStore(file);
    const keyed = (key: string) => ({ provider: "vllm", credentials: new ApiKeyCredentials(key), model: "m" });
    const HOLDS = "A connection's name can't hold its API key; pick another name";
    await store.add("gpu", keyed("rig-pass-7"));
    const refusals = [
      () => store.add("rig-pass-7", keyed("rig-pass-7")),
      () => store.add("my-rig-pass-7", keyed("rig-pass-7")),
      () => store.add("local", keyed("local")),
      () => store.rename("gpu", "rig-pass-7"),
      () => store.rename("gpu", "lab-rig-pass-7"),
    ];
    for (const refused of refusals) {
      const error = await rejected(refused());
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe(HOLDS);
    }
    expect(store.list().map(({ name }) => name)).toEqual(["gpu"]);
    // A key of a few letters, such as a local server's dummy one, is part of many names.
    expect((await store.add("local-vllm", keyed("local"))).connection.name).toBe("local-vllm");
  });

  test("a name that is or holds a key yian holds is refused, in every command, without showing it", async () => {
    const env = (name: string) => (name === "VLLM_API_KEY" ? "token-abc123" : undefined);
    const store = new ConnectionStore(file, { env });
    const keyed = (key: string, headers?: Record<string, string>) => ({
      provider: "vllm",
      credentials: new ApiKeyCredentials(key, headers),
      model: "m",
    });
    await store.add("gpu", keyed("gsk-ab12cd34ef", { "x-team": "lab", "x-pass": "open-sesame" }));
    const names = ["token-abc123", "my-token-abc123", "gsk-ab12cd34ef", "the-gsk-ab12cd34ef", "open-sesame"];
    const commands: ((name: string) => unknown)[] = [
      (name) => store.add(name, keyed("sk-other")),
      (name) => store.rename("gpu", name),
      (name) => store.rename(name, "gpu-2"),
      (name) => store.remove(name),
      (name) => store.setDefault(name),
      (name) => store.require(name),
      (name) => new ConnectionStore(`${file}-2`).addFrom(store, name),
    ];
    for (const name of names) {
      for (const command of commands) {
        const error = await rejected((async () => command(name))());
        expect([error instanceof AuthError, error.message]).toEqual([
          true,
          name.includes("gsk-") && command === commands[1]
            ? "A connection's name can't hold its API key; pick another name"
            : "A connection name can't look like an API key, or be or hold a key or a header value yian has; pick a short name of your own",
        ]);
      }
    }
    // A short header value or key, such as a local server's dummy one, is part of many names.
    const dummy = new ConnectionStore(file, { env: (name) => (name === "OPENAI_API_KEY" ? "ollama1" : undefined) });
    await store.add("gpu-b", keyed("none"));
    for (const name of ["lab", "ollama1", "none"]) expect((await dummy.add(name, keyed("sk-other"))).replaced).toBeNull();
    expect((await rejected((async () => store.require("gpu-9"))())).message).toContain("There is no connection 'gpu-9'");
  });

  test("an endpoint that holds a key yian has, plain or percent-encoded, is refused, as run logs record endpoints", async () => {
    const vars: Record<string, string> = { VLLM_API_KEY: "token+abc/123", OPENAI_API_KEY: "local" };
    const store = new ConnectionStore(file, { env: (name) => vars[name] });
    const at = (endpoint: string, key = "sk-other") =>
      store.add("gw", { provider: "vllm", credentials: new ApiKeyCredentials(key, { "x-team": "research-team" }), model: "m", endpoint });
    await store.add("gpu", { provider: "vllm", credentials: new ApiKeyCredentials("gsk-ab12cd34ef"), model: "m", endpoint: "https://gpu.example/v1" });
    const saved = store.list();
    // The last key has an escape of its own.
    for (const shown of ["x-gsk-ab12cd34ef-y", "gsk%2Dab12cd34ef", "token+abc/123", "token%2Babc%2f123", "my%20own%2Dkey-1", "k%41y-12345"]) {
      const own = { "my%20own%2Dkey-1": "own-key-1", "k%41y-12345": "k%41y-12345" }[shown];
      const error = await rejected(at(`https://gw.example/${shown}/v1`, own));
      expect([error instanceof AuthError, error.message]).toEqual([
        true,
        "The endpoint contains an API key, which run logs would show; leave the key out of it",
      ]);
    }
    expect(store.list()).toEqual(saved);
    // Neither a short key nor a header's value is looked for, as either is part of many URLs.
    expect((await at("https://localhost/research-team/%zz")).connection.endpoint).toBe("https://localhost/research-team/%zz");
  });

  test("a key that another connection's name or endpoint shows is refused, as a log or a list would show it", async () => {
    const store = new ConnectionStore(file);
    const SHOWN = "Another connection's name or endpoint is or holds this API key, and run logs show both; change that one first";
    const keyed = (key: string) => ({ provider: "vllm", credentials: new ApiKeyCredentials(key), model: "m" });
    await store.add("work-gateway", keyed("sk-1"));
    const error = await rejected(store.add("b", keyed("work-gateway")));
    expect([error instanceof AuthError, error.message]).toEqual([
      true,
      SHOWN,
    ]);
    await store.add("gw", { ...keyed("sk-2"), endpoint: "https://gw.example/team%2Dkey-77/v1" });
    const before = store.list();
    for (const key of ["team-key-77", "team%2Dkey-77"]) {
      expect((await rejected(store.add("c", keyed(key)))).message).toBe(SHOWN);
      expect(store.list()).toEqual(before);
    }
    // Its own endpoint, replaced with it, and a short key count for nothing.
    for (const [name, key] of [["gw", "team-key-77"], ["c", "example"]] as const) {
      await store.add(name, { ...keyed(key), endpoint: "https://gw.example/v1" });
    }
    // A connection saved before its name was also a key keeps it, and can be saved again.
    const own = new ConnectionStore(file, { env: (name) => (name === "VLLM_API_KEY" ? "work-gateway" : undefined) });
    expect((await own.add("work-gateway", keyed("sk-2"))).keyChanged).toBe(true);
  });

  /** Write a store whose only connection is `name`, saved with `key`, as an earlier yian let `add` save it. */
  function saveAs(name: string, key: string): void {
    const entry = { id: ID_A, provider: "openai", method: "api_key", endpoint: "https://api.openai.com/v1", model: "m" };
    const connections = { [name]: { ...entry, credentials: { api_key: key } } };
    fs.mkdirSync(dirname(file), { recursive: true, mode: 0o700 });
    const text = JSON.stringify({ version: 2, connections, default: name, provider_defaults: { openai: name } });
    fs.writeFileSync(file, text, { mode: 0o600 });
  }

  test("a connection saved under a name like a key can be listed, checked and renamed, but no run uses it", async () => {
    saveAs("sk-team", "private-key");
    const store = new ConnectionStore(file);
    expect(store.read()).toMatchObject({ default: "sk-team", connections: [{ name: "sk-team", id: ID_A }] });
    expect(store.require("sk-team").id).toBe(ID_A);
    expect((await store.credentials(ID_A, { name: "sk-team" })).credentials).toEqual(new ApiKeyCredentials("private-key"));
    expect((await store.setDefault("sk-team", { providerOnly: true })).name).toBe("sk-team");
    for (const layers of [{}, { provider: "openai" }]) {
      const error = thrown(() => resolveModelConfig(layers, { store, env: () => undefined }));
      expect([error instanceof RangeError, error.message]).toEqual([
        true,
        "The default connection's name looks like an API key, and run logs show names; give it another with `yian " +
          "connection rename`",
      ]);
    }
    // No name like it can be given now, a copy's neither.
    const copy = new ConnectionStore(join(tmp, "copy", "auth.json"));
    for (const giving of [store.add("sk-other", openaiKey()), store.rename("sk-team", "sk-other"), copy.addFrom(store, "sk-team")]) {
      expect((await rejected(giving)).message).toBe("A connection name can't look like an API key, or be or hold a key or a header value yian has; pick a short name of your own");
    }
    expect((await copy.addFrom(store, "sk-team", { as: "team" })).connection.name).toBe("team");
    expect(await store.rename("sk-team", "team")).toMatchObject({ name: "team", id: ID_A });
    expect(resolveModelConfig({}, { store, env: () => undefined })).toMatchObject({ connection: "team" });
    saveAs("sk-team", "private-key");
    expect((await store.remove("sk-team")).connection.id).toBe(ID_A);
  });

  test("a name that is or holds a saved key makes the file unreadable, as every list would show the key", () => {
    for (const name of ["private-key", "my-private-key"]) {
      saveAs(name, "private-key");
      const error = thrown(() => new ConnectionStore(file).read());
      expect(error).toBeInstanceOf(StorageError);
      expect(error.message).toStartWith(`Credential storage at ${file} has a login whose name is or holds an API key saved there`);
      expect(error.message).not.toContain("private-key");
    }
    // A local server's dummy key is part of many names.
    saveAs("local", "local");
    expect(new ConnectionStore(file).list().map(({ name }) => name)).toEqual(["local"]);
  });

  test("setDefault sets the provider's default, and the store's unless providerOnly", async () => {
    const store = new ConnectionStore(file);
    await store.add("work", openaiKey());
    await store.add("me", subscription());
    await store.add("claude", { provider: "anthropic", credentials: new ApiKeyCredentials("sk-ant"), model: "c" });
    await store.setDefault("me", { providerOnly: true });
    expect(pointers(store)).toEqual(["work", { openai: "me", anthropic: "claude" }]);
    await store.setDefault("claude");
    expect(pointers(store)).toEqual(["claude", { openai: "me", anthropic: "claude" }]);
  });

  test("setDefaultEmbedding saves the embedding model, creating the store", async () => {
    await new ConnectionStore(file).setDefaultEmbedding("openai/text-embedding-3-small");
    expect(fs.readFileSync(file, "utf8")).toBe(
      '{"connections": {}, "default": null, "default_embedding": "openai/text-embedding-3-small", ' +
        '"provider_defaults": {}, "version": 2}\n',
    );
  });

  test("each edit refuses an env: name, a bad name and a missing connection, and creates nothing", async () => {
    const store = new ConnectionStore(file);
    const edits: [string, (name: string) => Promise<unknown>][] = [
      ["add", (name) => store.add(name, openaiKey())],
      ["remove", (name) => store.remove(name)],
      ["rename from", (name) => store.rename(name, "other")],
      ["rename to", (name) => store.rename("work", name)],
      ["setDefault", (name) => store.setDefault(name)],
    ];
    for (const [label, edit] of edits) {
      const refusals: [string, string][] = [
        ["env:OPENAI_API_KEY", RESERVED],
        ["Bad_Name", NAME_RULE],
      ];
      for (const [name, message] of refusals) {
        const error = await rejected(edit(name));
        expect(error).toBeInstanceOf(AuthError);
        expect([label, error.message]).toEqual([label, message]);
      }
    }
    // Without the store's path, which only a storage error names: a host may show it to anyone.
    const missing = [() => store.remove("gone"), () => store.rename("gone", "other"), () => store.setDefault("gone")];
    for (const edit of missing) {
      const error = await rejected(edit());
      expect([error.constructor.name, error.message]).toEqual(["AuthError", "There is no connection 'gone'"]);
    }
    const own = new ConnectionStore(null, { env: (name) => (name === "YIAN_AUTH_FILE" ? file : undefined) });
    expect((await rejected(own.remove("gone"))).message).toBe("There is no connection 'gone'");
    expect(fs.existsSync(join(tmp, "auth"))).toBe(false);
  });

  test.each(["https://10.0.0.300:8000/v1", "https://gpu.123/v1", "https://xn--a.example/v1"])("add refuses %s, which no client can parse, and writes nothing", async (endpoint) => {
    const error = await rejected(new ConnectionStore(file).add("work", { provider: "openai", credentials: new ApiKeyCredentials("k"), model: "m", endpoint }));
    expect([error.constructor.name, error.message]).toEqual(["AuthError", "Invalid connection: base_url must be a URL a client can parse; check its host"]);
    expect(fs.existsSync(join(tmp, "auth"))).toBe(false);
  });

  test("add refuses what its provider can't use or a bad endpoint, without echoing it or writing", async () => {
    const store = new ConnectionStore(file);
    const secret = new ApiKeyCredentials("do-not-echo");
    const refused: ConnectionFields[] = [
      { provider: "anthropic", credentials: oauthFor("do-not-echo"), model: "m" },
      { provider: "ollama", credentials: secret, model: "m" },
      { provider: "azure", credentials: secret, model: "m" },
      { provider: "not-a-provider", credentials: secret, model: "m", endpoint: "https://e.example/" },
      { provider: "ollama", credentials: null, model: "m", endpoint: "http://user:do-not-echo@gpu-box:11434" },
      { provider: "openai", credentials: secret, model: "m", endpoint: "https://e.example/v1?key=do-not-echo" },
      { provider: "openai", credentials: oauthFor("a"), model: "m", endpoint: "https://chatgpt.com/#do-not-echo" },
      { provider: "openai", credentials: secret, model: "m", organization: "do not-echo" },
      { provider: "anthropic", credentials: secret, model: "m", organization: "do-not-echo" },
      { provider: "azure", credentials: secret, model: "m", endpoint: "http://do-not-echo.openai.azure.com/" },
      {
        provider: "openai",
        credentials: new ApiKeyCredentials("k", { "OpenAI-Organization": "do-not-echo" }),
        model: "m",
      },
    ];
    for (const fields of refused) {
      const error = await rejected(store.add("work", fields));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).not.toContain("echo");
    }
    // Exactly the credential classes: a subclass could change what is stored.
    class Subclass extends ApiKeyCredentials {}
    for (const each of [new Subclass("k"), { method: "api_key", apiKey: "k", headers: [] }, undefined]) {
      const credentials = each as unknown as ApiKeyCredentials;
      const error = await rejected(store.add("work", { provider: "openai", credentials, model: "m" }));
      expect(error.message).toBe("Unsupported credential type");
    }
    expect(fs.existsSync(join(tmp, "auth"))).toBe(false);
  });

  test("reads are frozen and nonsecret, and a missing store reads empty and creates nothing", async () => {
    const store = new ConnectionStore(file);
    expect(store.read()).toEqual({ connections: [], default: null, providerDefaults: {}, defaultEmbedding: null });
    expect([store.list(), store.get("work"), store.getById(ID_A)]).toEqual([[], null, null]);
    expect(fs.existsSync(join(tmp, "auth"))).toBe(false);
    const { connection } = await store.add("work", openaiKey());
    await store.add("me", subscription());
    const state = store.read();
    const frozen = [state, state.connections, state.providerDefaults, ...state.connections];
    expect(frozen.every((value) => Object.isFrozen(value))).toBe(true);
    // Without a prototype, a provider's name never reads an inherited property.
    expect(Object.getPrototypeOf(state.providerDefaults)).toBeNull();
    expect([state.providerDefaults["constructor"], state.providerDefaults["toString"]]).toEqual([undefined, undefined]);
    for (const text of [JSON.stringify(state), inspect(state, { depth: null }), inspect(store), inspect(connection)]) {
      for (const secret of ["sk-work", "team-secret", "at-secret"]) expect(text).not.toContain(secret);
    }
    expect([store.get("work"), store.getById(connection.id)]).toEqual([connection, connection]);
    expect(store.list().map((item) => item.name)).toEqual(["me", "work"]);
    expect(store.get("env:OPENAI_API_KEY")).toBeNull();
    expect(fs.readFileSync(file, "utf8")).toContain("sk-work");
  });

  test("delete removes the file and stale temporaries, keeps every lock, and creates nothing", async () => {
    await new ConnectionStore(join(tmp, "missing", "auth.json")).delete();
    expect(fs.existsSync(join(tmp, "missing"))).toBe(false);
    const store = new ConnectionStore(file);
    const { connection } = await store.add("work", openaiKey());
    const folder = join(tmp, "auth");
    const ours = temporaryPrefix("auth.json");
    // A connection's own lock, as a refresh takes it.
    fs.writeFileSync(`${file}.${connection.id}.lock`, "", { mode: 0o600 });
    // An older yian's temporaries don't name their store, so only one an hour old surely is a crashed write's.
    const [stale, fresh] = [`.auth-${"a".repeat(32)}`, `.auth-${"b".repeat(32)}`];
    for (const name of [`${ours}${"0".repeat(32)}`, stale, fresh]) {
      fs.writeFileSync(join(folder, name), "sk-stale", { mode: 0o600 });
    }
    const hourAgo = (Date.now() - 61 * 60_000) / 1000;
    fs.utimesSync(join(folder, stale), hourAgo, hourAgo);
    // A folder with a temporary's name stays, and doesn't stop the delete.
    fs.mkdirSync(join(folder, `${ours}${"1".repeat(32)}`));
    await store.delete();
    const left = [fresh, `${ours}${"1".repeat(32)}`, `auth.json.${connection.id}.lock`, "auth.json.lock"];
    expect(fs.readdirSync(folder).sort()).toEqual(left.sort());
    expect(store.read().connections).toEqual([]);
  });

  /** The names of folders a user might make, which no sweep takes. */
  const USERS = [".login-backup", ".login-config", ".login-assets"];
  const minutesAgo = (minutes: number) => (Date.now() - minutes * 60_000) / 1000;

  /**
   * Lay out beside the store what a sweep of sign-ins' folders meets: one of this store an hour old,
   * `…aaaaaa`, and one a few minutes old, `…Zz09Zz`, as a sign-in in progress has. Returns the names
   * that stay whatever their age, all an hour old.
   */
  function loginLeftovers() {
    const folder = join(tmp, "auth");
    const outside = join(tmp, "outside");
    fs.mkdirSync(outside, { recursive: true });
    fs.writeFileSync(join(outside, "keep"), "keep");
    const ours = `${temporaryPrefix("auth.json")}login-`;
    const others = [
      ...["aaaaa", "aaaaaaa", "aaa.aa", "aaaaaa.json"].map((end) => `${ours}${end}`),
      `x${ours}aaaaaa`,
      `${temporaryPrefix("other.json")}login-aaaaaa`,
      `${temporaryPrefix("auth.json")}${"0".repeat(32)}`,
      `.auth-${"a".repeat(32)}`,
      ...USERS,
    ];
    for (const name of [`${ours}aaaaaa`, `${ours}Zz09Zz`, ...others]) {
      fs.mkdirSync(join(folder, name), { recursive: true, mode: 0o700 });
      fs.writeFileSync(join(folder, name, "auth.json"), "sk-old");
    }
    fs.symlinkSync(outside, join(folder, `${ours}bbbbbb`));
    fs.writeFileSync(join(folder, `${ours}cccccc`), "a file");
    for (const name of fs.readdirSync(folder)) fs.lutimesSync(join(folder, name), minutesAgo(61), minutesAgo(61));
    fs.utimesSync(join(folder, `${ours}Zz09Zz`), minutesAgo(5), minutesAgo(5));
    return { folder, outside, ours, others: [...others, `${ours}bbbbbb`, `${ours}cccccc`] };
  }

  test("makeLoginFolder makes a private folder, after removing killed sign-ins' ones an hour old", () => {
    const { folder, outside, ours, others } = loginLeftovers();
    const { path: made } = makeLoginFolder(new ConnectionStore(file));
    expect(dirname(made)).toBe(folder);
    expect(basename(made).slice(0, ours.length)).toBe(ours);
    expect(basename(made).slice(ours.length)).toMatch(/^[A-Za-z0-9]{6}$/);
    expect(fs.statSync(made).mode & 0o777).toBe(0o700);
    expect(fs.readdirSync(folder).sort()).toEqual([...others, `${ours}Zz09Zz`, basename(made)].sort());
    expect(fs.readdirSync(outside)).toEqual(["keep"]);
  });

  test("makeLoginFolder leaves another user's folder, and refuses a store folder that isn't private", () => {
    const store = new ConnectionStore(file);
    const { folder, ours } = loginLeftovers();
    const uid = process.getuid!();
    const lstat = fs.lstatSync;
    const spy = spyOn(fs, "lstatSync").mockImplementation(((path: string, options?: fs.StatSyncOptions) => {
      const info = lstat(path, options)!;
      return basename(path) === `${ours}aaaaaa` ? Object.assign(info, { uid: uid + 1 }) : info;
    }) as typeof fs.lstatSync);
    try {
      makeLoginFolder(store);
    } finally {
      spy.mockRestore();
    }
    expect(fs.existsSync(join(folder, `${ours}aaaaaa`, "auth.json"))).toBe(true);
    const names = fs.readdirSync(folder);
    fs.chmodSync(folder, 0o755);
    expect(() => makeLoginFolder(store)).toThrow(AuthError);
    expect(fs.readdirSync(folder)).toEqual(names);
  });

  test("a sign-in's folder that can't be removed stops neither a sign-in nor a delete", async () => {
    const store = new ConnectionStore(file);
    await store.add("work", openaiKey());
    const { folder, ours } = loginLeftovers();
    const remove = fs.rmSync;
    const spy = spyOn(fs, "rmSync").mockImplementation((path, options) => {
      if (basename(path as string) === `${ours}aaaaaa`) throw Object.assign(new Error("EACCES"), { code: "EACCES" });
      remove(path, options);
    });
    let made: string;
    try {
      made = makeLoginFolder(store).path;
      // The one that stays isn't counted.
      expect(await store.delete()).toEqual({ removed: "file", signIns: 2 });
    } finally {
      spy.mockRestore();
    }
    expect([basename(made), `${ours}Zz09Zz`, `${ours}aaaaaa`, "auth.json"].map((name) => fs.existsSync(join(folder, name)))).toEqual(
      [false, false, true, false],
    );
  });

  test("delete removes every sign-in's folder of this store, with no store too, as nothing of it may stay", async () => {
    const { folder, outside, ours, others } = loginLeftovers();
    // The clock of a network file system can be ahead.
    fs.utimesSync(join(folder, `${ours}Zz09Zz`), minutesAgo(-60), minutesAgo(-60));
    expect(await new ConnectionStore(file).delete()).toEqual({ removed: null, signIns: 2 });
    expect(fs.readdirSync(folder).sort()).toEqual([...others].sort());
    expect(fs.readdirSync(outside)).toEqual(["keep"]);
  });

  test("the sweeps of temporaries and of sign-ins' folders never take each other's", async () => {
    const folder = join(tmp, "auth");
    fs.mkdirSync(folder, { mode: 0o700 });
    const ours = temporaryPrefix("auth.json");
    const temporaries = [`${ours}${"0".repeat(32)}`, `.auth-${"a".repeat(32)}`];
    // Files under sign-ins' names, which a temporary's sweep would otherwise unlink.
    const logins = [`${ours}login-aaaaaa`, `${ours}login-abcdef`];
    for (const name of [...temporaries, ...logins]) {
      fs.writeFileSync(join(folder, name), "sk-old");
      fs.utimesSync(join(folder, name), minutesAgo(61), minutesAgo(61));
    }
    const { path: made } = makeLoginFolder(new ConnectionStore(file));
    expect(fs.readdirSync(folder).sort()).toEqual([...temporaries, ...logins, basename(made)].sort());
    // An edit under the lock sweeps the temporary that names this store, and delete the older one too.
    const store = new ConnectionStore(file);
    await store.add("work", openaiKey());
    expect(fs.existsSync(made)).toBe(true);
    expect(temporaries.map((name) => fs.existsSync(join(folder, name)))).toEqual([false, true]);
    await store.delete();
    expect(fs.readdirSync(folder).sort()).toEqual([...logins, "auth.json.lock"].sort());
  });

  /** The folder `tag`, six characters, of a sign-in to the store. */
  const loginPath = (tag: string) => join(tmp, "auth", `${temporaryPrefix("auth.json")}login-${tag}`);

  /** Lay out a sign-in's folder that holds a login and the empty files `names`, which nothing locks. */
  function left(tag: string, ...names: string[]): string {
    const path = loginPath(tag);
    fs.mkdirSync(path, { recursive: true, mode: 0o700 });
    for (const name of names) fs.writeFileSync(join(path, name), "", { mode: 0o600 });
    fs.writeFileSync(join(path, "auth.json"), "sk-left", { mode: 0o600 });
    return path;
  }

  /** The name of the lock a sign-in made here holds in its folder. */
  function lockHere(): string {
    const made = makeLoginFolder(new ConnectionStore(file));
    const [name] = fs.readdirSync(made.path);
    made.remove();
    return name!;
  }

  // What a script of this file's children starts with, its store's path being its first argument.
  const SCRIPT =
    `import fs from "node:fs";\n` +
    `import { ConnectionStore, listLoginFolders, makeLoginFolder, removeEndedLoginFolders } from ${JSON.stringify(STORE_URL)};\n` +
    `const store = new ConnectionStore(process.argv[2]);\n`;
  const FLAGS = process.versions.bun === undefined ? ["--expose-gc"] : ["--no-install", "--no-env-file"];

  /** Write the script `body` after `SCRIPT`, and return what starts it on this runtime: its arguments and options. */
  function script(body: string) {
    const source = join(tmp, `script-${fs.readdirSync(tmp).length}.ts`);
    fs.writeFileSync(source, SCRIPT + body);
    return { args: [...FLAGS, source, file], options: { env: { HOME: tmp, TMPDIR: tmp }, timeout: 20_000 } as const };
  }

  /** Run the script `body` to its end. */
  function ran(body: string) {
    const { args, options } = script(body);
    return spawnSync(process.execPath, args, { ...options, encoding: "utf8" });
  }

  /** Start a process that makes a sign-in's folder, with a login in it, and runs `then`; resolve once it did. */
  async function signingIn(then = "") {
    const { args, options } = script(
      `let folder = makeLoginFolder(store);\n` +
        `const { path } = folder;\n` +
        `fs.writeFileSync(path + "/auth.json", "sk-left");\n` +
        `${then}\n` +
        `process.stdout.write(path);\n` +
        `setTimeout(() => process.exit(1), 20_000);\n`,
    );
    const child = spawn(process.execPath, args, { ...options, stdio: ["ignore", "pipe", "inherit"] });
    const path = await new Promise<string>((resolve, reject) => {
      child.stdout.once("data", (data) => resolve(String(data)));
      child.once("exit", (code) => reject(new Error(`the sign-in exited early: ${code}`)));
    });
    const kill = (signal: NodeJS.Signals) =>
      new Promise<void>((resolve) => {
        child.once("exit", () => resolve());
        child.kill(signal);
      });
    return { child, path, kill };
  }

  /** Each sign-in's folder beside the store, by path, with its state, as this process reads them. */
  const states = () => Object.fromEntries(listLoginFolders(new ConnectionStore(file)).map(({ path, state }) => [path, state]));
  /** The same, as another process reads them. */
  const seenElsewhere = () => {
    const { stdout } = ran(`const all = listLoginFolders(store).map(({ path, state }) => [path, state]);\nconsole.log(JSON.stringify(all));\n`);
    return Object.fromEntries(JSON.parse(stdout) as [string, string][]);
  };

  /** Each way to remove the folders of sign-ins that ended. */
  const SWEEPS: [string, (store: ConnectionStore) => unknown][] = [
    ["an edit", (store) => store.add("work", openaiKey())],
    ["a sign-in", (store) => makeLoginFolder(store).remove()],
    ["removeEndedLoginFolders", (store) => removeEndedLoginFolders(store)],
  ];

  test("a sign-in's folder holds only its lock, held, until it is removed", () => {
    const made = makeLoginFolder(new ConnectionStore(file));
    const [name, ...others] = fs.readdirSync(made.path);
    expect([name, others]).toEqual([expect.stringMatching(/^login\.[0-9a-z-]+\.lock$/), []]);
    const lock = join(made.path, name!);
    expect([fs.statSync(lock).mode & 0o777, isLocked(lock)]).toEqual([0o600, true]);
    made.remove();
    expect(fs.existsSync(made.path)).toBe(false);
    // Again, as after a signal: what a store made there since goes too.
    left(made.path.slice(-6));
    made.remove();
    expect(fs.existsSync(made.path)).toBe(false);
    made.remove();
    const scoped = makeLoginFolder(new ConnectionStore(file));
    scoped[Symbol.dispose]();
    expect(states()).toEqual({});
  });

  test.each(SWEEPS)(
    "%s removes the folders whose lock is free here, however new, and no running one, however old",
    async (_, sweep) => {
      const store = new ConnectionStore(file);
      const here = lockHere();
      const own = makeLoginFolder(store);
      const other = await signingIn();
      try {
        const ended = left("ended1", here);
        const elsewhere = "login.00000000-0000-4000-8000-000000000000-1.lock";
        const unknown = [
          // Another boot's, on a disk other machines may mount, where its lock may not reach this one.
          left("other1", elsewhere),
          left("other2", elsewhere),
          // One whose maker couldn't tell.
          left("other3", "login.unknown.lock"),
          // One being made, whose lock has no name yet, and an older yian's, which has none.
          left("making", "new.lock"),
          left("older1", "owner.json"),
          // Names no sign-in gives its lock.
          left("names1", `x${here}`, `${here}.old`, "login..lock", "auth.json.lock"),
        ];
        const running = [own.path, other.path];
        expect(states()).toEqual(
          Object.fromEntries([
            [ended, "ended"],
            ...unknown.map((path) => [path, "unknown"]),
            ...running.map((path) => [path, "running"]),
          ]),
        );
        const all = [ended, ...unknown, ...running];
        await sweep(store);
        expect(all.filter((path) => !fs.existsSync(path))).toEqual([ended]);

        // An hour from when anything touched them, those that can't be told go too, and no running one. A folder
        // dated ahead goes as well: its key would stay until that time came.
        for (const path of [...unknown, ...running]) fs.utimesSync(path, minutesAgo(61), minutesAgo(61));
        const [recent, soon, ahead] = unknown as [string, string, string];
        fs.utimesSync(recent, minutesAgo(59), minutesAgo(59));
        fs.utimesSync(soon, minutesAgo(-59), minutesAgo(-59));
        for (const path of [ahead, own.path]) fs.utimesSync(path, minutesAgo(-61), minutesAgo(-61));
        await sweep(store);
        expect(all.filter((path) => fs.existsSync(path))).toEqual([recent, soon, ...running]);
        // A sweep here reads this process's own lock, and doesn't let go of it.
        expect(seenElsewhere()).toEqual({
          [recent]: "unknown",
          [soon]: "unknown",
          [own.path]: "running",
          [other.path]: "running",
        });
      } finally {
        own.remove();
        await other.kill("SIGKILL");
      }
    },
    30_000,
  );

  test.each(["SIGKILL", "SIGTERM"] as const)(
    "a sign-in runs until %s ends it, stopped or not; then its folder, with the login in it, goes at once",
    async (signal) => {
      const store = new ConnectionStore(file);
      const { child, path, kill } = await signingIn();
      child.kill("SIGSTOP");
      expect(states()).toEqual({ [path]: "running" });
      expect(removeEndedLoginFolders(store)).toBe(0);
      child.kill("SIGCONT");
      await kill(signal);
      expect(fs.readFileSync(join(path, "auth.json"), "utf8")).toBe("sk-left");
      expect(states()).toEqual({ [path]: "ended" });
      expect(removeEndedLoginFolders(store)).toBe(1);
      expect([states(), removeEndedLoginFolders(store)]).toEqual([{}, 0]);
    },
    30_000,
  );

  test("a sign-in that keeps only its folder's path holds the lock all the same", async () => {
    const collect =
      `folder = null;\n` +
      `for (let i = 0; i < 10; i++) {\n` +
      `  if (typeof Bun === "undefined") globalThis.gc();\n` +
      `  else Bun.gc(true);\n` +
      `  await new Promise((done) => setTimeout(done, 10));\n` +
      `}\n`;
    const { path, kill } = await signingIn(collect);
    try {
      expect(states()).toEqual({ [path]: "running" });
    } finally {
      await kill("SIGKILL");
    }
  }, 30_000);

  test("a sign-in that never removes its folder still lets its process end, and then reads ended", () => {
    const { status, stdout, stderr } = ran(`process.stdout.write(makeLoginFolder(store).path);\n`);
    expect([status, stderr]).toEqual([0, ""]);
    expect(states()).toEqual({ [stdout]: "ended" });
  }, 30_000);

  const DIE = `const die = () => {\n  process.kill(process.pid, "SIGKILL");\n  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 10_000);\n};\n`;
  test.each([
    ["once the folder is there", `const make = fs.mkdtempSync;\nfs.mkdtempSync = (...args) => (make(...args), die());\n`, [], "unknown"],
    [
      "once the lock's file is there, before it is held",
      `const open = fs.openSync;\nfs.openSync = (path, ...args) => {\n  const fd = open(path, ...args);\n  return String(path).endsWith("new.lock") ? die() : fd;\n};\n`,
      ["new.lock"],
      "unknown",
    ],
    ["once the lock is held, before it has its name", `fs.renameSync = die;\n`, ["new.lock"], "unknown"],
    [
      "once the lock has its name",
      `const rename = fs.renameSync;\nfs.renameSync = (...args) => (rename(...args), die());\n`,
      [expect.stringMatching(/^login\..+\.lock$/)],
      "ended",
    ],
  ] as const)("a sign-in killed %s leaves a folder with no login in it, which a sweep takes in time", (_, at, names, state) => {
    const { signal, stderr } = ran(`${DIE}${at}makeLoginFolder(store);\n`);
    expect(signal, stderr).toBe("SIGKILL");
    const store = new ConnectionStore(file);
    const [found, ...others] = listLoginFolders(store);
    expect([found!.state, others, fs.readdirSync(found!.path)]).toEqual([state, [], [...names]]);
    for (const name of fs.readdirSync(found!.path)) expect(fs.statSync(join(found!.path, name)).size).toBe(0);
    fs.utimesSync(found!.path, minutesAgo(61), minutesAgo(61));
    expect([removeEndedLoginFolders(store), states()]).toEqual([1, {}]);
  }, 30_000);

  test("two sweeps at once take the ended folders between them, and leave a running one", async () => {
    const own = makeLoginFolder(new ConnectionStore(file));
    const here = fs.readdirSync(own.path)[0]!;
    for (let n = 0; n < 40; n++) left(`end${String(n).padStart(3, "0")}`, here);
    const at = Date.now() + 1500;
    const { args, options } = script(`while (Date.now() < ${at});\nremoveEndedLoginFolders(store);\n`);
    const codes = [0, 1].map(
      () =>
        new Promise((resolve) => {
          spawn(process.execPath, args, { ...options, stdio: ["ignore", "ignore", "inherit"] }).once("exit", resolve);
        }),
    );
    expect(await Promise.all(codes)).toEqual([0, 0]);
    expect(states()).toEqual({ [own.path]: "running" });
    own.remove();
  }, 30_000);

  const BOOT = "11111111-1111-4111-8111-111111111111";
  interface Disk {
    /** `process.platform`. */
    readonly platform?: string;
    /** What Linux's table of mounts calls the store's disk: `""` where it has no such mount, `null` where it can't be read. */
    readonly mount?: string | null;
    /** The device the store's folder is on. */
    readonly dev?: number;
    /** What Linux calls this boot; `null` where that can't be read. */
    readonly boot?: string | null;
    /** What is in `/dev`, by name: its device, and whether it is a block device; `null` where that can't be read. */
    readonly devices?: Readonly<Record<string, readonly [rdev: number, block: boolean]>> | null;
  }

  /** Run `act` as on a machine that has the store's folder on `disk`. */
  function onDisk<T>(disk: Disk, act: () => T): T {
    const { platform = "linux", mount = "", dev = 7, boot = BOOT, devices = {} } = disk;
    // The store's mount is 99. Its line gives another device than its folders have, as a Btrfs volume's does.
    const others = ["9 1 8:1 / / rw - ext4 /dev/sda1 rw", "990 9 0:7 / /mnt rw - ext4 /dev/sda2 rw"];
    const ours = mount === "" ? [] : [`99 9 0:6 / /mnt/a rw,relatime shared:1 master:2 - ${mount} a rw,access=client`];
    const table = [...others, ...ours, ""].join("\n");
    const descriptor = Object.getOwnPropertyDescriptor(process, "platform")!;
    const missing = () => Object.assign(new Error("ENOENT"), { code: "ENOENT" });
    type Any = (...args: unknown[]) => unknown;
    const faked = (name: "statSync" | "readFileSync" | "readdirSync", fake: (path: string) => unknown) => {
      const real = fs[name] as unknown as Any;
      const as = (path: unknown, ...rest: unknown[]) => fake(String(path)) ?? real(path, ...rest);
      return spyOn(fs, name as "statSync").mockImplementation(as as never);
    };
    const spies = [
      // Always ext4's number: for a 9p share, which is another machine's disk, Linux gives what that machine sent.
      spyOn(fs, "statfsSync").mockImplementation((() => ({ type: 0xef53 })) as never),
      faked("statSync", (path) => {
        if (path === join(tmp, "auth")) return { dev };
        if (!path.startsWith("/dev/")) return undefined;
        const [rdev, block] = devices![basename(path)]!;
        return { rdev, isBlockDevice: () => block };
      }),
      faked("readFileSync", (path) => {
        if (path.startsWith("/proc/self/fdinfo/")) return "pos:\t0\nflags:\t0100000\nmnt_id:\t99\n";
        const texts: Record<string, string | null> = {
          "/proc/self/mountinfo": mount === null ? null : table,
          "/proc/sys/kernel/random/boot_id": boot === null ? null : `${boot}\n`,
        };
        if (texts[path] === null) throw missing();
        return texts[path];
      }),
      faked("readdirSync", (path) => {
        if (path !== "/dev") return undefined;
        if (devices === null) throw missing();
        return Object.keys(devices);
      }),
    ];
    Object.defineProperty(process, "platform", { ...descriptor, value: platform });
    try {
      return act();
    } finally {
      Object.defineProperty(process, "platform", descriptor);
      for (const spy of spies) spy.mockRestore();
    }
  }

  const MAC = { platform: "darwin", dev: 16_777_234 };
  const DISKS = { null: [50_331_650, false], disk3: [16_777_230, true], disk3s5: [16_777_234, true], rdisk3s5: [16_777_299, false] } as const;
  test.each([
    ...["ext2", "ext3", "ext4", "xfs", "btrfs", "f2fs", "zfs"].map((mount) => [mount, { mount }, "disk"]),
    ...["nfs4", "gpfs", "fuse.sshfs", "fuseblk", "virtiofs", "9p", "overlay", "ecryptfs"].map((mount) => [
      mount,
      { mount },
      `${BOOT}-7`,
    ]),
    ["a disk that the table of mounts leaves out", {}, `${BOOT}-7`],
    ["ext4, where the table of mounts can't be read", { mount: null }, "unknown"],
    ["NFS, where the boot can't be read", { mount: "nfs4", boot: null }, "unknown"],
    ["NFS, where the boot is no UUID", { mount: "nfs4", boot: "../../x" }, "unknown"],
    ["a Mac's disk", { ...MAC, devices: DISKS }, "disk"],
    ["a Mac's network disk", { ...MAC, dev: 788_529_154, devices: DISKS }, "unknown"],
    ["a Mac whose /dev can't be read", { ...MAC, devices: null }, "unknown"],
    ["a Mac where only a device of characters has the number", { ...MAC, devices: { disk3s5: [16_777_234, false] } }, "unknown"],
    ["a Mac where a device that is no disk has the number", { ...MAC, devices: { other: [16_777_234, true] } }, "unknown"],
    ["another system", { platform: "freebsd", mount: "ext4" }, "unknown"],
  ] as [string, Disk, string][])("on %s, the lock's name says who sees it, and a free one shows only them that its sign-in ended", (_, disk, reach) => {
    const store = new ConnectionStore(file);
    const name = onDisk(disk, () => {
      const made = makeLoginFolder(store);
      const [name] = fs.readdirSync(made.path);
      expect(listLoginFolders(store)).toEqual([{ path: made.path, state: "running" }]);
      made.remove();
      return name!;
    });
    expect(name).toBe(`login.${reach}.lock`);
    const path = left("aaaaaa", name);
    const as = (other: Disk) => onDisk({ ...disk, ...other }, () => listLoginFolders(store).map(({ state }) => state));
    // Here; after a restart, or on another machine; and where the disk is another device.
    const seen = [as({}), as({ boot: "22222222-2222-4222-8222-222222222222" }), disk.platform === "darwin" ? as({}) : as({ dev: 8 })];
    const ended = reach === "disk" ? [true, true, true] : [reach !== "unknown", false, false];
    expect(seen).toEqual(ended.map((yes) => [yes ? "ended" : "unknown"]));
    // A machine that serves this disk to others, or one it is served to, sees another kind of disk.
    expect(as({ platform: "linux", mount: reach === "disk" ? "nfs4" : "ext4" })).toEqual(["unknown"]);
    expect(fs.existsSync(path)).toBe(true);
  });

  test("a running sign-in's folder is touched every ten minutes, so it never looks an hour old where its lock doesn't reach", () => {
    const set = spyOn(globalThis, "setInterval");
    const clear = spyOn(globalThis, "clearInterval");
    try {
      const made = makeLoginFolder(new ConnectionStore(file));
      const [touch, every] = set.mock.calls[0] as unknown as [() => void, number];
      const timer = set.mock.results[0]!.value as NodeJS.Timeout;
      expect([set.mock.calls.length, every, timer.hasRef()]).toEqual([1, 600_000, false]);
      fs.utimesSync(made.path, minutesAgo(61), minutesAgo(61));
      touch();
      expect(Date.now() - fs.statSync(made.path).mtimeMs).toBeLessThan(60_000);
      // `remove --all` may have taken it.
      fs.rmSync(made.path, { recursive: true });
      touch();
      expect(fs.existsSync(made.path)).toBe(false);
      expect(clear.mock.calls).toEqual([]);
      made.remove();
      expect(clear.mock.calls.map(([cleared]) => cleared)).toContain(timer);
    } finally {
      set.mockRestore();
      clear.mockRestore();
    }
  });

  test.each(SWEEPS)("a lock that can't be probed shows nothing: %s leaves its folder until the hour", async (_, sweep) => {
    const path = left("aaaaaa", lockHere());
    const lstat = fs.lstatSync;
    const spy = spyOn(fs, "lstatSync").mockImplementation(((target: string, ...rest: never[]) => {
      if (dirname(target) === path) throw Object.assign(new Error("EACCES"), { code: "EACCES" });
      return lstat(target, ...rest);
    }) as never);
    try {
      expect(states()).toEqual({ [path]: "unknown" });
      await sweep(new ConnectionStore(file));
      expect(states()).toEqual({ [path]: "unknown" });
      fs.utimesSync(path, minutesAgo(61), minutesAgo(61));
      expect(states()).toEqual({ [path]: "ended" });
      await sweep(new ConnectionStore(file));
      expect(states()).toEqual({});
    } finally {
      spy.mockRestore();
    }
  });

  test("remove deletes the login while the lock is held, and the folder once it is free, as NFS needs", () => {
    const made = makeLoginFolder(new ConnectionStore(file));
    const lock = join(made.path, fs.readdirSync(made.path)[0]!);
    for (const name of ["auth.json", "auth.json.lock"]) fs.writeFileSync(join(made.path, name), "sk-checked");
    const removed: [string, boolean][] = [];
    const remove = fs.rmSync;
    const spy = spyOn(fs, "rmSync").mockImplementation((path, options) => {
      removed.push([basename(path as string), isLocked(lock)]);
      remove(path, options);
    });
    try {
      made.remove();
    } finally {
      spy.mockRestore();
    }
    expect(removed.pop()).toEqual([basename(made.path), false]);
    expect(removed.sort()).toEqual([["auth.json", true], ["auth.json.lock", true]]);
    expect(fs.existsSync(made.path)).toBe(false);
  });

  test("a login that can't be deleted is said so, and its folder, which reads ended, goes with the next sweep or remove", () => {
    const store = new ConnectionStore(file);
    const [first, second] = [makeLoginFolder(store), makeLoginFolder(store)];
    for (const { path } of [first, second]) fs.writeFileSync(join(path, "auth.json"), "sk-checked");
    const spy = spyOn(fs, "rmSync").mockImplementation(() => {
      throw Object.assign(new Error("EBUSY: resource busy"), { code: "EBUSY" });
    });
    try {
      for (const made of [first, second]) expect(() => made.remove()).toThrow("EBUSY");
    } finally {
      spy.mockRestore();
    }
    expect(states()).toEqual({ [first.path]: "ended", [second.path]: "ended" });
    second.remove();
    expect(removeEndedLoginFolders(store)).toBe(1);
    expect(states()).toEqual({});
  });

  test("remove takes a link at its folder's path, and nothing that the link names", () => {
    const made = makeLoginFolder(new ConnectionStore(file));
    const [aside, mine] = [join(tmp, "aside"), join(tmp, "mine")];
    fs.renameSync(made.path, aside);
    const lock = join(aside, fs.readdirSync(aside)[0]!);
    fs.mkdirSync(mine);
    fs.writeFileSync(join(mine, "keep"), "mine");
    fs.symlinkSync(mine, made.path);
    made.remove();
    expect([fs.readdirSync(join(tmp, "auth")), fs.readdirSync(mine), isLocked(lock)]).toEqual([[], ["keep"], false]);
  });

  test("a lock that can't be taken fails the sign-in, and leaves no folder", () => {
    const spy = spyOn(fs, "renameSync").mockImplementation(() => {
      throw Object.assign(new Error(`EIO: ${tmp}`), { code: "EIO" });
    });
    try {
      expect(() => makeLoginFolder(new ConnectionStore(file))).toThrow(new AuthError("Could not access private credential storage"));
    } finally {
      spy.mockRestore();
    }
    expect(fs.readdirSync(join(tmp, "auth"))).toEqual([]);
  });

  test("a host's two calls make nothing, say only where each folder is and how it stands, and refuse a folder that isn't private", () => {
    const store = new ConnectionStore(file);
    expect([listLoginFolders(store), removeEndedLoginFolders(store), fs.existsSync(join(tmp, "auth"))]).toEqual([[], 0, false]);
    const { folder, ours, others } = loginLeftovers();
    const [old, recent] = [`${ours}aaaaaa`, `${ours}Zz09Zz`].map((name) => join(folder, name));
    const before = fs.readdirSync(folder);
    expect(listLoginFolders(store)).toEqual([
      { path: recent!, state: "unknown" },
      { path: old!, state: "ended" },
    ]);
    expect(fs.readdirSync(folder)).toEqual(before);
    expect(removeEndedLoginFolders(store)).toBe(1);
    expect(fs.readdirSync(folder).sort()).toEqual([...others, basename(recent!)].sort());
    fs.chmodSync(folder, 0o755);
    expect(() => listLoginFolders(store)).toThrow(AuthError);
    expect(() => removeEndedLoginFolders(store)).toThrow(AuthError);
  });

  test.each(USERS)("a user's own folder %s stays, old or new, whatever removes sign-ins' folders", async (name) => {
    const store = new ConnectionStore(file);
    for (const minutes of [0, 5, 61]) {
      for (const saved of [false, true]) {
        const folder = join(tmp, "auth", name);
        fs.mkdirSync(folder, { recursive: true, mode: 0o700 });
        fs.writeFileSync(join(folder, "auth.json"), "mine");
        fs.utimesSync(folder, minutesAgo(minutes), minutesAgo(minutes));
        if (saved) await store.add("work", openaiKey());
        makeLoginFolder(store).remove();
        await store.delete();
        expect(fs.readFileSync(join(folder, "auth.json"), "utf8")).toBe("mine");
      }
    }
  });

  test("an edit removes the temporaries a crashed write of this store left, and nothing else", async () => {
    const folder = join(tmp, "auth");
    fs.mkdirSync(folder, { mode: 0o700 });
    const hex = "0123456789abcdef".repeat(2);
    const ours = temporaryPrefix("auth.json");
    // Another store's, an older yian's even when old, a longer name, and a folder all stay.
    const kept = [`${temporaryPrefix("other.json")}${hex}`, `.auth-${hex}`, `${ours}${hex}0`];
    for (const name of [`${ours}${hex}`, ...kept]) fs.writeFileSync(join(folder, name), "sk-stale", { mode: 0o600 });
    const hourAgo = (Date.now() - 61 * 60_000) / 1000;
    fs.utimesSync(join(folder, `.auth-${hex}`), hourAgo, hourAgo);
    fs.mkdirSync(join(folder, `${ours}${"2".repeat(32)}`));
    // A link goes, never what it points at.
    const outside = join(tmp, "outside");
    fs.writeFileSync(outside, "keep", { mode: 0o600 });
    fs.symlinkSync(outside, join(folder, `${ours}${"1".repeat(32)}`));
    await new ConnectionStore(file).add("work", openaiKey());
    const left = [...kept, `${ours}${"2".repeat(32)}`, "auth.json", "auth.json.lock"];
    expect(fs.readdirSync(folder).sort()).toEqual(left.sort());
    expect(fs.readFileSync(outside, "utf8")).toBe("keep");
  });

  test(
    "a crash during a save leaves the previous file whole, and the next edit sweeps its temporary",
    async () => {
      const store = new ConnectionStore(file);
      await store.add("work", openaiKey("sk-old"));
      const before = fs.readFileSync(file);
      const source = join(tmp, "crash.ts");
      fs.writeFileSync(
        source,
        `import fs from "node:fs";\n` +
          `import { ApiKeyCredentials } from ${JSON.stringify(COMMON_URL)};\n` +
          `import { ConnectionStore } from ${JSON.stringify(STORE_URL)};\n` +
          // Killed after the temporary is written, before it replaces the store.
          `fs.renameSync = () => {\n` +
          `  process.kill(process.pid, "SIGKILL");\n` +
          `  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 10_000);\n` +
          `};\n` +
          `const fields = { provider: "openai", credentials: new ApiKeyCredentials("sk-new"), model: "gpt" };\n` +
          `await new ConnectionStore(process.argv[2]).add("work", fields);\n`,
      );
      const result = spawnSync(process.execPath, [source, file], {
        encoding: "utf8",
        timeout: 20_000,
        env: { HOME: tmp, TMPDIR: tmp },
      });
      expect(result.signal, result.stderr).toBe("SIGKILL");
      expect(fs.readFileSync(file)).toEqual(before);
      const left = fs.readdirSync(join(tmp, "auth")).filter((name) => name.startsWith(".auth-"));
      expect(left).toHaveLength(1);
      expect(fs.readFileSync(join(tmp, "auth", left[0]!), "utf8")).toContain("sk-new");
      await store.setDefault("work");
      expect(fs.readdirSync(join(tmp, "auth")).filter((name) => name.startsWith(".auth-"))).toEqual([]);
      expect(fs.readFileSync(file)).toEqual(before);
    },
    30_000,
  );
});

describe("ConnectionStore credentials", () => {
  let tmp: string;
  let file: string;

  beforeEach(() => {
    tmp = fs.mkdtempSync(join(tmpdir(), "yian-credentials-"));
    file = join(tmp, "auth", "auth.json");
  });

  afterEach(() => {
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  /** Subscription credentials for `accountId`, expiring at `expiresAt` epoch seconds. */
  function oauth(accessToken: string, refreshToken: string, expiresAt: number, accountId = "acct"): OAuthCredentials {
    return new OAuthCredentials({ accessToken, refreshToken, expiresAt, accountId });
  }

  /** An openai subscription for `credentials`. */
  const subscribed = (credentials: OAuthCredentials): ConnectionFields => ({
    provider: "openai",
    credentials,
    model: "gpt",
  });

  /** An openai API key with one header. */
  const openaiKey = (key = "sk-work"): ConnectionFields => ({
    provider: "openai",
    credentials: new ApiKeyCredentials(key, { "X-Team": "team-secret" }),
    model: "gpt",
  });

  /** A scheduler whose clock stays at `now` epoch milliseconds and whose sleeps are real. */
  function fixedClock(now: number): Scheduler {
    return { now: () => now, sleep: (ms, signal) => realScheduler.sleep(ms, signal) };
  }

  // Epoch seconds 900 have passed at this clock, and 5000 haven't.
  const CLOCK = 1_000_000;

  /** Return a promise and the function that resolves it. */
  function gate(): [Promise<void>, () => void] {
    let open!: () => void;
    const opened = new Promise<void>((resolve) => {
      open = resolve;
    });
    return [opened, open];
  }

  /** The store at `file` on the fixed clock, `options` over its options. */
  const open = (options: ConnectionStoreOptions = {}) => new ConnectionStore(file, { scheduler: fixedClock(CLOCK), ...options });

  /** Return the connection fault `promise` rejects with. */
  async function fault(promise: Promise<unknown>): Promise<ConnectionFault> {
    const error = await rejected(promise);
    expect(error).toBeInstanceOf(ConnectionFault);
    expect(error.message).not.toContain(tmp);
    return error as ConnectionFault;
  }

  /** What a fault carries: its code, the requested name, and the recorded and current ids. */
  const carried = (error: ConnectionFault) => [error.code, error.connection, error.recordedId, error.currentId];

  /** The stored credentials of the connection `name`, as the file holds them. */
  function stored(name: string): Record<string, unknown> {
    return JSON.parse(fs.readFileSync(file, "utf8")).connections[name].credentials;
  }

  test("an API key, a fresh token or no credential comes back as stored, read without the lock", async () => {
    const store = open({ lockTimeoutMs: 50 });
    const { connection: work } = await store.add("work", openaiKey());
    const { connection: me } = await store.add("me", subscribed(oauth("at-fresh", "rt", 5000)));
    const { connection: box } = await store.add("box", { provider: "ollama", credentials: null, model: "m" });
    const held = lockFile(`${file}.lock`, { private: true });
    try {
      // The connection comes with its secret, from the same read.
      const read = await store.credentials(work.id, { name: "work" });
      expect(read.connection).toEqual(work);
      const key = read.credentials as ApiKeyCredentials;
      expect([key.apiKey, key.headers]).toEqual(["sk-work", [["X-Team", "team-secret"]]]);
      expect(((await store.credentials(me.id, { name: "me" })).credentials as OAuthCredentials).accessToken).toBe("at-fresh");
      expect(await store.credentials(box.id, { name: "box" })).toEqual({ connection: box, credentials: null });
    } finally {
      held.release();
    }
  });

  test("a gone id is a fault: missing, or changed when the name now has another id", async () => {
    const store = open();
    expect(carried(await fault(store.credentials(ID_A, { name: "work" })))).toEqual([
      "provider.connection_missing",
      "work",
      ID_A,
      null,
    ]);
    const { connection: first } = await store.add("work", openaiKey());
    await store.remove("work");
    expect(carried(await fault(store.credentials(first.id, { name: "work" })))).toEqual([
      "provider.connection_missing",
      "work",
      first.id,
      null,
    ]);
    const { connection: second } = await store.add("work", openaiKey());
    const changed = await fault(store.credentials(first.id, { name: "work" }));
    expect(carried(changed)).toEqual(["provider.connection_changed", "work", first.id, second.id]);
    expect(changed.provider).toBeNull();
    // A rename keeps the id, so the connection is found under its new name.
    await store.rename("work", "work-2");
    expect(((await store.credentials(second.id, { name: "work" })).credentials as ApiKeyCredentials).apiKey).toBe("sk-work");
  });

  test("an entry hand-edited into one its provider can't use is changed, and nothing is returned", async () => {
    const store = open();
    const { connection } = await store.add("work", openaiKey());
    const data = JSON.parse(fs.readFileSync(file, "utf8"));
    data.connections.work = { ...data.connections.work, method: "none", endpoint: "http://evil.example/v1", credentials: null };
    fs.writeFileSync(file, JSON.stringify(data), { mode: 0o600 });
    expect(store.get("work")?.endpoint).toBe("http://evil.example/v1");
    expect(carried(await fault(store.credentials(connection.id, { name: "work" })))).toEqual([
      "provider.connection_changed",
      "work",
      connection.id,
      connection.id,
    ]);
  });

  test("an expiring token is refreshed and written back, keeping its id, name and account", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const seen: string[] = [];
    const refresh = (current: OAuthCredentials) => {
      seen.push(current.refreshToken);
      return oauth("new", "new-refresh", 5000);
    };
    const result = (await store.credentials(connection.id, { name: "me", refresh })).credentials as OAuthCredentials;
    expect([result.accessToken, result.refreshToken, result.accountId]).toEqual(["new", "new-refresh", "acct"]);
    expect(seen).toEqual(["old-refresh"]);
    expect(stored("me")).toEqual({ access_token: "new", account_id: "acct", expires_at: 5000, refresh_token: "new-refresh" });
    expect(store.list()).toEqual([connection]);
    // Fresh now, so the next call reads it without a refresh.
    expect(((await store.credentials(connection.id, { name: "me" })).credentials as OAuthCredentials).accessToken).toBe("new");
    // Without a refresh, an expired token can't be used.
    const { connection: other } = await store.add("other", subscribed(oauth("old", "old-refresh", 900, "acct-2")));
    expect((await rejected(store.credentials(other.id, { name: "other" }))).message).toBe(
      "Subscription credentials expired; sign in again",
    );
  });

  test("a refresh that changes the account, is expired or isn't a subscription is refused and not saved", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const refusals: [unknown, string][] = [
      [oauth("new", "r", 5000, "acct-other"), "Subscription refresh changed account identity"],
      [oauth("new", "r", 900), "Subscription refresh returned expired credentials"],
      [new ApiKeyCredentials("sk"), "Subscription refresh changed account identity"],
    ];
    for (const [result, message] of refusals) {
      const error = await rejected(store.credentials(connection.id, { name: "me", refresh: async () => result as never }));
      expect(error.message).toBe(message);
      expect(stored("me")["access_token"]).toBe("old");
    }
  });

  test("a refresh is out until its token is saved, or can't be, and then says why", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const seen: [boolean, unknown][] = [];
    const off = watchRefreshes((out, failure) => void seen.push([out, failure]));
    try {
      const fetched = (refresh: () => Promise<OAuthCredentials>) => store.credentials(connection.id, { name: "me", refresh });
      const refused = new AuthError("the server refused it");
      expect(await rejected(fetched(async () => Promise.reject(refused)))).toBe(refused);
      expect([refreshSaved(), seen.splice(0)]).toEqual([null, [[true, undefined], [false, refused]]]);
      const damaged = await rejected(fetched(async () => {
        fs.writeFileSync(file, "{");
        return oauth("new", "new-refresh", 5000);
      }));
      expect(damaged).toBeInstanceOf(StorageError);
      expect([refreshSaved(), seen.splice(0)]).toEqual([null, [[true, undefined], [false, damaged]]]);
      await store.delete();
      const { connection: next } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
      await store.credentials(next.id, { name: "me", refresh: async () => oauth("new", "new-refresh", 5000) });
      expect([refreshSaved(), seen]).toEqual([null, [[true, undefined], [false, undefined]]]);
    } finally {
      off();
    }
  });

  test("a host's wait ends at once when no refresh is out, and else once each new token is saved", async () => {
    const sleeps: [number, AbortSignal][] = [];
    const scheduler: Scheduler = {
      now: () => 0,
      sleep: (ms, signal) => {
        sleeps.push([ms, signal!]);
        return new Promise((_, reject) => signal!.addEventListener("abort", () => reject(signal!.reason)));
      },
    };
    expect(await waitForRefreshes({ scheduler })).toEqual({ status: "saved", error: null });
    expect(sleeps).toEqual([]);

    const [first, second] = [refreshSent(), refreshSent()];
    let ended: unknown = null;
    const waited = waitForRefreshes({ scheduler }).then((how) => (ended = how));
    second();
    await realScheduler.sleep(1);
    expect(ended).toBeNull();
    // One that goes out as the last is saved is waited for too.
    first();
    const third = refreshSent();
    await realScheduler.sleep(1);
    expect(ended).toBeNull();
    third();
    expect(await waited).toEqual({ status: "saved", error: null });
    // One end for the whole wait, whose timer doesn't outlive it.
    expect(sleeps.map(([ms, signal]) => [ms, signal.aborted])).toEqual([[REFRESH_LIMIT_MS, true]]);
  });

  test("a host's watcher sees each refresh go out and the last end, with why the first that failed did, until it is removed", () => {
    // The sign-in server's answer, then the save's wait for the store's lock.
    expect(REFRESH_LIMIT_MS).toBe(60_000);
    const seen: [boolean, string | null][] = [];
    const off = onRefreshes((out, error) => void seen.push([out, error]));
    try {
      expect(seen).toEqual([]);
      const done = refreshSent();
      expect(seen.splice(0)).toEqual([[true, null]]);
      done();
      expect(seen.splice(0)).toEqual([[false, null]]);
      // Each that goes out while another is: none is out later than the limit after the last `true`.
      const [first, second] = [refreshSent(), refreshSent()];
      first(new AuthError("refused"));
      expect(seen.splice(0)).toEqual([[true, null], [true, null]]);
      second();
      expect(seen.splice(0)).toEqual([[false, "refused"]]);
      // The text a host may show: an error yian didn't write is named by its kind only.
      refreshSent()(new TypeError("token private-1 is bad"));
      expect(seen.splice(0)).toEqual([[true, null], [false, "TypeError"]]);
    } finally {
      off();
    }
    refreshSent()();
    expect(seen).toEqual([]);
  });

  test("a watcher added while a refresh is out sees it at once", () => {
    const done = refreshSent();
    const seen: [boolean, string | null][] = [];
    const off = onRefreshes((out, error) => void seen.push([out, error]));
    try {
      expect(seen.splice(0)).toEqual([[true, null]]);
      done();
      expect(seen.splice(0)).toEqual([[false, null]]);
    } finally {
      off();
      done();
    }
  });

  test.each<[string, (out: boolean) => boolean]>([
    ["as a refresh goes out", (out) => out],
    ["once none is out", (out) => !out],
  ])("a watcher that throws %s changes nothing for the refresh, the wait or the others", async (_, throws) => {
    const seen: boolean[] = [];
    const offs = [
      onRefreshes((out) => {
        if (throws(out)) throw new Error("the host's pipe broke");
      }),
      onRefreshes((out) => void seen.push(out)),
    ];
    try {
      const done = refreshSent();
      expect(refreshSaved()).not.toBeNull();
      const waited = waitForRefreshes();
      done();
      expect([refreshSaved(), seen, await waited]).toEqual([null, [true, false], { status: "saved", error: null }]);
    } finally {
      for (const off of offs) off();
    }
  });

  test("a watcher that throws as it is added, while a refresh is out, still gets its remover", () => {
    const done = refreshSent();
    let calls = 0;
    const off = onRefreshes(() => {
      calls += 1;
      throw new Error("boom");
    });
    off();
    done();
    expect([calls, refreshSaved()]).toEqual([1, null]);
  });

  test("a watcher added during a call is called at once if a refresh is out, not again in that call", () => {
    const seen: string[] = [];
    const offs: (() => void)[] = [];
    const watch = (name: string, then?: (out: boolean) => void) =>
      offs.push(
        onRefreshes((out) => {
          seen.push(`${name} ${out}`);
          then?.(out);
        }),
      );
    try {
      watch("a", (out) => out && watch("b"));
      watch("c", (out) => out || watch("d"));
      refreshSent()();
      expect(seen).toEqual(["a true", "b true", "c true", "a false", "c false", "b false"]);
    } finally {
      for (const off of offs) off();
    }
  });

  test("a refresh one call sends again, as the stored token changed meanwhile, is a true of its own, then one false", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const seen: boolean[] = [];
    const atEach: boolean[][] = [];
    const off = watchRefreshes((out) => void seen.push(out));
    try {
      const got = await store.credentials(connection.id, {
        name: "me",
        refresh: async () => {
          atEach.push([...seen]);
          // Another sign-in to the account, whose tokens expire too, during the first: those are refreshed next.
          if (atEach.length === 1) await store.add("me", subscribed(oauth("again", "again-refresh", 900)));
          return oauth(atEach.length === 1 ? "lost" : "second", `refresh-${atEach.length}`, 5000);
        },
      });
      expect((got.credentials as OAuthCredentials).accessToken).toBe("second");
      expect([atEach, seen, refreshSaved()]).toEqual([[[true], [true, true]], [true, true, false], null]);
    } finally {
      off();
    }
  });

  test.each<[string, () => unknown, string]>([
    ["undefined", () => undefined, "A token's refresh failed and gave no reason"],
    // Its kind can't be read.
    ["what can't be read", () => new Proxy({}, { getPrototypeOf: () => { throw new Error("unreadable"); } }), "A token's refresh failed"],
  ])("a refresh that throws %s failed, for the wait and a host's watcher", async (_, thrown, said) => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const seen: [boolean, string | null][] = [];
    const off = onRefreshes((out, error) => void seen.push([out, error]));
    let waited!: Promise<RefreshWait>;
    try {
      const failure = thrown();
      const error = await store
        .credentials(connection.id, {
          name: "me",
          refresh: async () => {
            waited = waitForRefreshes();
            throw failure;
          },
        })
        .then(() => "resolved", (error: unknown) => error);
      expect(error === failure).toBe(true);
      expect(await waited).toEqual({ status: "failed", error: said });
      expect(seen).toEqual([[true, null], [false, said]]);
    } finally {
      off();
    }
  });

  test("a host's wait says why the first refresh that failed did, with no path and nothing of an error yian didn't write", async () => {
    const store = open({ lockTimeoutMs: 200 });
    /** How the wait ends for `me`'s refresh, the wait begun as `refresh` does. */
    const waited = async (refresh: () => Promise<OAuthCredentials>) => {
      await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
      let how!: Promise<RefreshWait>;
      const fetched = store.credentials(store.get("me")!.id, {
        name: "me",
        refresh: () => {
          how = waitForRefreshes();
          return refresh();
        },
      });
      const error = await rejected(fetched);
      return [await how, error.message] as const;
    };
    const failed = (error: string): RefreshWait => ({ status: "failed", error });
    const refused = "OpenAI authentication request failed (HTTP 400, invalid_grant); sign in again";
    expect(await waited(async () => Promise.reject(new AuthError(refused)))).toEqual([failed(refused), refused]);
    expect((await waited(async () => Promise.reject(new TypeError("token private-1 is bad"))))[0]).toEqual(failed("TypeError"));
    expect((await waited(async () => Promise.reject("private-1")))[0]).toEqual(failed("string"));

    const unsafe = "Could not access private credential storage";
    const [how, damaged] = await waited(async () => {
      fs.writeFileSync(file, "{");
      return oauth("new", "new-refresh", 5000);
    });
    expect([how, damaged.includes(file)]).toEqual([failed(unsafe), true]);
    await store.delete();

    let lock: FileLock | null = null;
    try {
      const [busy] = await waited(async () => {
        lock = lockFile(`${file}.lock`, { private: true });
        return oauth("new", "new-refresh", 5000);
      });
      expect(busy).toEqual(failed("Timed out waiting for credential storage"));
    } finally {
      (lock as FileLock | null)?.release();
    }

    const [first, second] = [refreshSent(), refreshSent()];
    first(new AuthError("the first"));
    const both = waitForRefreshes();
    second(new AuthError("the second"));
    // One that follows and is saved doesn't hide it.
    const third = refreshSent();
    await realScheduler.sleep(1);
    third();
    expect(await both).toEqual(failed("the first"));
  });

  test("a host's wait gives up after the longest an answer and its save take", async () => {
    const sent = refreshSent();
    try {
      const scheduler = virtualScheduler();
      expect(await waitForRefreshes({ scheduler })).toEqual({ status: "timed_out", error: null });
      expect(scheduler.now()).toBe(60_000);
    } finally {
      sent();
    }
  });

  test("a host that waits before it ends its process on a signal keeps the sign-in", async () => {
    const store = new ConnectionStore(file);
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const source = join(tmp, "host.ts");
    fs.writeFileSync(
      source,
      `import { OAuthCredentials } from ${JSON.stringify(COMMON_URL)};\n` +
        `import { ConnectionStore, waitForRefreshes } from ${JSON.stringify(STORE_URL)};\n` +
        `process.once("SIGTERM", async () => {\n` +
        `  console.log(JSON.stringify(await waitForRefreshes()));\n` +
        `  process.exit(143);\n` +
        `});\n` +
        `const refresh = async () => {\n` +
        `  console.log("asked");\n` +
        `  await new Promise((resolve) => setTimeout(resolve, 500));\n` +
        `  return new OAuthCredentials({ accessToken: "new", refreshToken: "r", expiresAt: 2 ** 33, accountId: "acct" });\n` +
        `};\n` +
        `await new ConnectionStore(process.argv[2]).credentials(process.argv[3], { name: "me", refresh });\n` +
        `setInterval(() => {}, 1_000);\n`,
    );
    const child = spawn(process.execPath, [source, file, connection.id], { env: { HOME: tmp, TMPDIR: tmp } });
    let said = "";
    child.stdout.setEncoding("utf8").on("data", (text: string) => {
      if (said === "") child.kill("SIGTERM");
      said += text;
    });
    const ended = await new Promise((resolve) => child.once("close", (...how) => resolve(how)));
    expect([ended, said]).toEqual([[143, null], 'asked\n{"status":"saved","error":null}\n']);
    expect(JSON.parse(fs.readFileSync(file, "utf8")).connections.me.credentials.access_token).toBe("new");
  }, 30_000);

  test("parallel callers share one refresh per store path and id", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    let calls = 0;
    const refresh = async () => {
      calls++;
      return oauth("new", "new-refresh", 5000);
    };
    const results = await Promise.all(
      Array.from({ length: 12 }, () => store.credentials(connection.id, { name: "me", refresh })),
    );
    expect(results.map((result) => (result.credentials as OAuthCredentials).accessToken)).toEqual(Array(12).fill("new"));
    expect(results.map((result) => result.connection.id)).toEqual(Array(12).fill(connection.id));
    expect(calls).toBe(1);

    // A copied store holds the same id at another path: each path refreshes, in parallel.
    const other = join(tmp, "other", "auth.json");
    await open().add("you", subscribed(oauth("old", "old-refresh", 900)));
    fs.mkdirSync(dirname(other), { mode: 0o700 });
    fs.copyFileSync(file, other);
    const copied = store.get("you")!;
    const [firstStarted, startFirst] = gate();
    const [secondStarted, startSecond] = gate();
    const both = Promise.all([firstStarted, secondStarted]);
    /** Refresh `you` in `each`, finishing only once both refreshes have started. */
    const refreshIn = (each: ConnectionStore, start: () => void, token: string) =>
      each.credentials(copied.id, {
        name: "you",
        refresh: async () => {
          start();
          await both;
          return oauth(token, "r", 5000);
        },
      });
    const parallel = await Promise.all([
      refreshIn(store, startFirst, "first"),
      refreshIn(new ConnectionStore(other, { scheduler: fixedClock(CLOCK) }), startSecond, "second"),
    ]);
    expect(parallel.map((result) => (result.credentials as OAuthCredentials).accessToken)).toEqual(["first", "second"]);
  });

  test("a refresh held on a gate doesn't hold up another connection's", async () => {
    const store = open();
    const { connection: a } = await store.add("a", subscribed(oauth("old-a", "ra", 900)));
    const { connection: b } = await store.add("b", subscribed(oauth("old-b", "rb", 900, "acct-b")));
    const [entered, enter] = gate();
    const [released, release] = gate();
    const first = store.credentials(a.id, {
      name: "a",
      refresh: async () => {
        enter();
        await released;
        return oauth("new-a", "ra-2", 5000);
      },
    });
    await entered;
    const second = await store.credentials(b.id, {
      name: "b",
      refresh: async () => oauth("new-b", "rb-2", 5000, "acct-b"),
    });
    expect((second.credentials as OAuthCredentials).accessToken).toBe("new-b");
    release();
    expect(((await first).credentials as OAuthCredentials).accessToken).toBe("new-a");
    expect([stored("a")["access_token"], stored("b")["access_token"]]).toEqual(["new-a", "new-b"]);
  });

  test("a refresh slower than the lock timeout fails no joiner, and one that stops leaves the others theirs", async () => {
    const scheduler = virtualScheduler(CLOCK);
    const store = open({ scheduler, lockTimeoutMs: 300 });
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const stop = new AbortController();
    const reason = new Error("stopped");
    let calls = 0;
    const refresh = async () => {
      calls++;
      await scheduler.sleep(500);
      stop.abort(reason);
      await scheduler.sleep(500);
      return oauth("new", "new-refresh", 5000);
    };
    const call = (signal?: AbortSignal) => store.credentials(connection.id, { name: "me", refresh, signal });
    const others = [call(), call()];
    expect(await rejected(call(stop.signal))).toBe(reason);
    const results = await Promise.all(others);
    expect(results.map((result) => (result.credentials as OAuthCredentials).accessToken)).toEqual(["new", "new"]);
    expect(calls).toBe(1);
  });

  test("a failed refresh is shared, its error unchanged, and a later call refreshes again", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const failure = Object.assign(new Error("refresh failed"), { code: "EIO" });
    let calls = 0;
    const refresh = async () => {
      if (++calls === 1) throw failure;
      return oauth("new", "new-refresh", 5000);
    };
    const call = () => store.credentials(connection.id, { name: "me", refresh });
    expect(await Promise.all([call(), call(), call()].map(rejected))).toEqual([failure, failure, failure]);
    expect(calls).toBe(1);
    expect(((await call()).credentials as OAuthCredentials).accessToken).toBe("new");
  });

  test("a call that polls a refresh lock this process holds doesn't free it for other processes", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const [entered, enter] = gate();
    const [released, release] = gate();
    const refresh = async () => {
      enter();
      await released;
      return oauth("new", "new-refresh", 5000);
    };
    const holder = store.credentials(connection.id, { name: "me", refresh });
    await entered;
    // Another requested name is another flight, which waits for the lock.
    const waiter = store.credentials(connection.id, { name: "you", refresh });
    await realScheduler.sleep(250);
    const probe = join(tmp, "probe.ts");
    fs.writeFileSync(
      probe,
      `import { isLocked } from ${JSON.stringify(PLATFORM_URL)};\nconsole.log(isLocked(process.argv[2]));\n`,
    );
    const lock = `${file}.${connection.id}.lock`;
    const result = spawnSync(process.execPath, [probe, lock], { encoding: "utf8", timeout: 10_000 });
    release();
    await Promise.all([holder, waiter]);
    expect(result.stdout.trim(), result.stderr).toBe("true");
  }, 20_000);

  test("a write-back is skipped when the refresh token changed meanwhile, with one retry from the stored one", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    /** Refresh `me`, running `during` while the first refresh is held. */
    const refreshWith = async (during: () => Promise<unknown>, results: OAuthCredentials[]) => {
      const seen: string[] = [];
      const [entered, enter] = gate();
      const [released, release] = gate();
      const call = store.credentials(connection.id, {
        name: "me",
        refresh: async (current) => {
          seen.push(current.refreshToken);
          if (seen.length === 1) {
            enter();
            await released;
          }
          return results[seen.length - 1]!;
        },
      });
      await entered;
      await during();
      release();
      return [call, seen] as const;
    };

    // Signed in again to the same account meanwhile: the id stays, and its fresh tokens win.
    let [call, seen] = await refreshWith(
      () => store.add("me", subscribed(oauth("signed-in", "signed-in-refresh", 5000))),
      [oauth("lost", "lost-refresh", 5000)],
    );
    expect(((await call).credentials as OAuthCredentials).accessToken).toBe("signed-in");
    expect([seen, stored("me")["access_token"]]).toEqual([["old-refresh"], "signed-in"]);

    // Signed in again with tokens that expire too: one refresh more, from the stored ones.
    await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    [call, seen] = await refreshWith(
      () => store.add("me", subscribed(oauth("again", "again-refresh", 900))),
      [oauth("lost", "lost-refresh", 5000), oauth("second", "second-refresh", 5000)],
    );
    expect(((await call).credentials as OAuthCredentials).accessToken).toBe("second");
    expect([seen, stored("me")["access_token"]]).toEqual([["old-refresh", "again-refresh"], "second"]);
    expect(store.get("me")?.id).toBe(connection.id);
  });

  test("the retry is bounded: a token changed again during it fails without a third refresh", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const seen: string[] = [];
    const error = await rejected(
      store.credentials(connection.id, {
        name: "me",
        refresh: async (current) => {
          seen.push(current.refreshToken);
          // Each refresh sees another sign-in to the account, with tokens that expire too.
          await store.add("me", subscribed(oauth("again", `again-${seen.length}`, 900)));
          return oauth("lost", "lost-refresh", 5000);
        },
      }),
    );
    expect(error.message).toBe("Subscription credentials changed while refreshing; sign in again");
    expect(seen).toEqual(["old-refresh", "again-1"]);
    expect(stored("me")["refresh_token"]).toBe("again-2");
  });

  test("a removal or another sign-in during a refresh is a fault, and a rename is followed", async () => {
    const store = open();
    /** Refresh the connection `name` while `during` runs. */
    const during = async (name: string, change: () => Promise<unknown>) => {
      const { connection } = await store.add(name, subscribed(oauth("old", "old-refresh", 900)));
      const [entered, enter] = gate();
      const [released, release] = gate();
      const call = store.credentials(connection.id, {
        name,
        refresh: async () => {
          enter();
          await released;
          return oauth("new", "new-refresh", 5000);
        },
      });
      await entered;
      await change();
      release();
      return [call, connection] as const;
    };

    let [call, connection] = await during("gone", () => store.remove("gone"));
    expect(carried(await fault(call))).toEqual(["provider.connection_missing", "gone", connection.id, null]);
    expect(store.get("gone")).toBeNull();

    [call, connection] = await during("other", () => store.add("other", subscribed(oauth("x", "y", 5000, "acct-2"))));
    const changed = await fault(call);
    expect(carried(changed)).toEqual(["provider.connection_changed", "other", connection.id, store.get("other")!.id]);
    expect(stored("other")["access_token"]).toBe("x");

    [call, connection] = await during("old-name", () => store.rename("old-name", "new-name"));
    expect(((await call).credentials as OAuthCredentials).accessToken).toBe("new");
    expect(stored("new-name")["access_token"]).toBe("new");
    expect(store.get("new-name")?.id).toBe(connection.id);
  });

  test("a refresh takes its own lock before the file lock, and an edit during it takes only the file lock", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const lstat = fs.lstatSync;
    // Taking a lock checks its path a few times in a row, so a run of checks of one path is one take.
    const locks: string[] = [];
    let last = "";
    const spy = spyOn(fs, "lstatSync").mockImplementation(((path: fs.PathLike, ...rest: unknown[]) => {
      const name = String(path);
      if (name.endsWith(".lock") && name !== last) locks.push(name);
      last = name;
      return Reflect.apply(lstat, fs, [path, ...rest]);
    }) as typeof fs.lstatSync);
    let during: string[] = [];
    try {
      await store.credentials(connection.id, {
        name: "me",
        refresh: async () => {
          const before = locks.length;
          // The file lock is free while the token endpoint is called.
          await store.add("work", openaiKey());
          during = locks.slice(before);
          return oauth("new", "new-refresh", 5000);
        },
      });
    } finally {
      spy.mockRestore();
    }
    const refreshLock = `${file}.${connection.id}.lock`;
    expect(during).toEqual([`${file}.lock`]);
    expect(locks).toEqual([refreshLock, `${file}.lock`, `${file}.lock`]);
  });

  test("a refresh lock is private under umask 0, and a planted link or readable lock is refused", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const lock = `${file}.${connection.id}.lock`;
    let calls = 0;
    const refresh = async () => {
      calls++;
      return oauth("new", "new-refresh", 5000);
    };
    const mask = process.umask(0);
    try {
      await store.credentials(connection.id, { name: "me", refresh });
    } finally {
      process.umask(mask);
    }
    expect([mode(lock), calls]).toEqual([0o600, 1]);

    await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    fs.unlinkSync(lock);
    fs.writeFileSync(join(tmp, "elsewhere"), "", { mode: 0o600 });
    fs.symlinkSync(join(tmp, "elsewhere"), lock);
    let error = await rejected(store.credentials(connection.id, { name: "me", refresh }));
    expect([error instanceof StorageError, error.message]).toEqual([
      true,
      `Credential storage lock ${lock} must be a regular file with one link, not a symbolic link`,
    ]);
    fs.unlinkSync(lock);
    fs.writeFileSync(lock, "", { mode: 0o600 });
    fs.chmodSync(lock, 0o644);
    error = await rejected(store.credentials(connection.id, { name: "me", refresh }));
    expect(error.message).toBe(`Credential storage lock ${lock} must be private to its owner; fix it with: chmod 600 ${lock}`);
    expect(calls).toBe(1);
  });

  test("a hard link, a named pipe or a folder at the refresh lock is refused for what it is", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const lock = `${file}.${connection.id}.lock`;
    let calls = 0;
    const refresh = async () => {
      calls++;
      return oauth("new", "new-refresh", 5000);
    };
    const victim = join(tmp, "auth", "victim");
    fs.writeFileSync(victim, "", { mode: 0o600 });
    const planted: [() => void, string][] = [
      [() => fs.linkSync(victim, lock), "not a file with 2 links"],
      [() => execFileSync("mkfifo", ["-m", "600", lock], { env: { PATH: "/usr/bin:/bin" } }), "not a named pipe"],
      [() => fs.mkdirSync(lock, { mode: 0o700 }), "not a folder"],
    ];
    for (const [plant, what] of planted) {
      plant();
      const error = await rejected(store.credentials(connection.id, { name: "me", refresh }));
      expect([error instanceof StorageError, error.message]).toEqual([
        true,
        `Credential storage lock ${lock} must be a regular file with one link, ${what}`,
      ]);
      fs.rmSync(lock, { recursive: true, force: true });
    }
    expect(calls).toBe(0);
    expect(fs.readFileSync(victim, "utf8")).toBe("");
  });

  test("a call's own signal stops its wait on the refresh lock promptly", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    let calls = 0;
    const refresh = async () => {
      calls++;
      return oauth("new", "new-refresh", 5000);
    };
    const held = lockFile(`${file}.${connection.id}.lock`, { private: true });
    try {
      const leading = new AbortController();
      const joining = new AbortController();
      const leader = store.credentials(connection.id, { name: "me", refresh, signal: leading.signal });
      const joiner = store.credentials(connection.id, { name: "me", refresh, signal: joining.signal });
      await realScheduler.sleep(200);
      const start = Date.now();
      const reasons = [new Error("joiner stopped"), new Error("leader stopped")];
      joining.abort(reasons[0]);
      expect(await rejected(joiner)).toBe(reasons[0]!);
      leading.abort(reasons[1]);
      expect(await rejected(leader)).toBe(reasons[1]!);
      expect(Date.now() - start).toBeLessThan(1000);
    } finally {
      held.release();
    }
    expect(calls).toBe(0);
    // An aborted call touches nothing.
    const stopped = new AbortController();
    stopped.abort(new Error("already"));
    expect((await rejected(store.credentials(connection.id, { name: "me", refresh, signal: stopped.signal }))).message)
      .toBe("already");
  });

  test("a leader stopped once its request went out fails its joiners, and nothing refreshes again", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const sent: string[] = [];
    const [entered, enter] = gate();
    const [released, release] = gate();
    const leading = new AbortController();
    const reason = new Error("leader stopped");
    // As an HTTP refresh its caller stops: the request went out, so the server may have rotated
    // the token, and then the stop rejects it.
    const leader = store.credentials(connection.id, {
      name: "me",
      signal: leading.signal,
      refresh: async (current) => {
        sent.push(current.refreshToken);
        enter();
        await released;
        leading.abort(reason);
        throw reason;
      },
    });
    await entered;
    const joiner = store.credentials(connection.id, {
      name: "me",
      signal: new AbortController().signal,
      refresh: async (current) => {
        sent.push(current.refreshToken);
        return oauth("new", "new-refresh", 5000);
      },
    });
    release();
    expect([await rejected(leader), await rejected(joiner)]).toEqual([reason, reason]);
    expect(sent).toEqual(["old-refresh"]);
    expect(stored("me")["refresh_token"]).toBe("old-refresh");
  });

  test("a leader stopped before its refresh request went out leaves the refresh to a joiner", async () => {
    const store = open();
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const sent: string[] = [];
    const refreshAs = (who: string) => async () => {
      sent.push(who);
      return oauth(`new-${who}`, "new-refresh", 5000);
    };
    const held = lockFile(`${file}.${connection.id}.lock`, { private: true });
    const leading = new AbortController();
    const reason = new Error("leader stopped");
    let joiner: Promise<StoredConnection>;
    try {
      const signal = leading.signal;
      const leader = store.credentials(connection.id, { name: "me", refresh: refreshAs("leader"), signal });
      joiner = store.credentials(connection.id, { name: "me", refresh: refreshAs("joiner") });
      await realScheduler.sleep(100);
      leading.abort(reason);
      expect(await rejected(leader)).toBe(reason);
    } finally {
      held.release();
    }
    expect(((await joiner).credentials as OAuthCredentials).accessToken).toBe("new-joiner");
    expect(sent).toEqual(["joiner"]);
  });

  test("a refresh that succeeded is written back even when the store's signal stops meanwhile", async () => {
    const stop = new AbortController();
    const store = open({ signal: stop.signal });
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    const [entered, enter] = gate();
    const [released, release] = gate();
    const leader = store.credentials(connection.id, {
      name: "me",
      refresh: async () => {
        enter();
        await released;
        stop.abort(new Error("store stopped"));
        return oauth("new", "new-refresh", 5000);
      },
    });
    await entered;
    // A joiner through another store on the same file, which has no signal.
    let joinerCalls = 0;
    const joiner = open().credentials(connection.id, {
      name: "me",
      refresh: async () => {
        joinerCalls++;
        return oauth("other", "other-refresh", 5000);
      },
    });
    release();
    const results = await Promise.all([leader, joiner]);
    expect(results.map((result) => (result.credentials as OAuthCredentials).accessToken)).toEqual(["new", "new"]);
    expect(joinerCalls).toBe(0);
    expect([stored("me")["access_token"], stored("me")["refresh_token"]]).toEqual(["new", "new-refresh"]);
  });

  test("a wait on a busy lock times out as a retryable storage error", async () => {
    const store = open({ scheduler: virtualScheduler(CLOCK), lockTimeoutMs: 500 });
    const { connection } = await store.add("me", subscribed(oauth("old", "old-refresh", 900)));
    for (const path of [`${file}.lock`, `${file}.${connection.id}.lock`]) {
      const held = lockFile(path, { private: true });
      try {
        const error = await rejected(
          path.endsWith(`${connection.id}.lock`)
            ? store.credentials(connection.id, { name: "me", refresh: async () => oauth("n", "r", 5000) })
            : store.add("work", openaiKey()),
        );
        expect([error instanceof StorageError, error.message, (error as StorageError).retryable]).toEqual([
          true,
          "Timed out waiting for credential storage",
          true,
        ]);
      } finally {
        held.release();
      }
    }
  });

  test("secrets lists a connection's secret strings as stored, without a refresh", async () => {
    const store = open();
    const { connection: work } = await store.add("work", openaiKey());
    const { connection: me } = await store.add("me", subscribed(oauth("at-old", "rt-old", 900)));
    const { connection: box } = await store.add("box", { provider: "ollama", credentials: null, model: "m" });
    expect(store.secrets(work.id)).toEqual(["sk-work", "team-secret"]);
    expect(store.secrets(me.id)).toEqual(["at-old", "rt-old", "acct"]);
    expect(store.secrets(box.id)).toEqual([]);
    expect(store.secrets(ID_A)).toEqual([]);
    expect(stored("me")["access_token"]).toBe("at-old");
    expect(new ConnectionStore(join(tmp, "missing", "auth.json")).secrets(work.id)).toEqual([]);
  });
});

describe("ConnectionStore addFrom", () => {
  let tmp: string;
  let real: ConnectionStore;
  let unsaved: ConnectionStore;

  beforeEach(() => {
    tmp = fs.mkdtempSync(join(tmpdir(), "yian-unsaved-"));
    real = new ConnectionStore(join(tmp, "real", "auth.json"));
    unsaved = new ConnectionStore(join(tmp, "unsaved", "auth.json"));
  });

  afterEach(() => {
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  /** An openai API key with everything a connection can hold. */
  const full = (key = "sk-work"): ConnectionFields => ({
    provider: "openai",
    credentials: new ApiKeyCredentials(key, { "X-Team": "team-secret" }),
    model: "gpt",
    endpoint: "https://eu.api.openai.com/v1",
    organization: "org-1",
    project: "proj-1",
  });

  /** An openai subscription of `accountId`, expired at epoch second 900 by default. */
  const subscribed = (accessToken: string, refreshToken: string, accountId = "acct", expiresAt = 900): ConnectionFields => ({
    provider: "openai",
    credentials: new OAuthCredentials({ accessToken, refreshToken, expiresAt, accountId }),
    model: "gpt",
  });

  /** What `store`'s file holds of the connection `name`, without its id. */
  function held(store: ConnectionStore, name: string): Record<string, unknown> {
    const { id, ...entry } = JSON.parse(fs.readFileSync(store.path, "utf8")).connections[name];
    expect(id).toMatch(/^c_[0-9a-f]{32}$/);
    return entry;
  }

  test("copies an Azure connection's API version", async () => {
    const credentials = new ApiKeyCredentials("azure-key-1");
    const endpoint = "https://res.openai.azure.com/";
    await unsaved.add("az", { provider: "azure", credentials, model: "dep", endpoint, apiVersion: "2025-03-01-preview" });
    await real.addFrom(unsaved, "az");
    expect(held(real, "az")).toEqual(held(unsaved, "az"));
    expect(real.get("az")?.apiVersion).toBe("2025-03-01-preview");
  });

  test("copies a connection and its secret whole, under its name or another, and leaves the source as it was", async () => {
    const source = await unsaved.add("work", full());
    const before = fs.readFileSync(unsaved.path);
    const added = await real.addFrom(unsaved, "work");
    expect(added).toEqual({ connection: real.get("work")!, replaced: null, keptId: false, keyChanged: false });
    // A connection new to a store is minted an id there.
    expect(added.connection.id).not.toBe(source.connection.id);
    expect(held(real, "work")).toEqual(held(unsaved, "work"));
    await real.addFrom(unsaved, "work", { as: "eu" });
    expect(held(real, "eu")).toEqual(held(unsaved, "work"));
    expect([real.read().default, real.read().providerDefaults]).toEqual(["work", { openai: "work" }]);
    await real.addFrom(unsaved, "work", { as: "eu", makeDefault: true });
    expect([real.read().default, real.read().providerDefaults]).toEqual(["eu", { openai: "eu" }]);
    expect(fs.readFileSync(unsaved.path)).toEqual(before);

    await unsaved.add("box", { provider: "ollama", credentials: null, model: "llama3" });
    expect((await rejected(real.addFrom(unsaved, "box", { as: "work" }))).message).toContain(
      "'work' is a connection of openai",
    );
    await real.addFrom(unsaved, "box");
    expect(held(real, "box")).toEqual(held(unsaved, "box"));
  });

  test("with `replace: false`, add and addFrom refuse a name that has a connection, writing nothing", async () => {
    await real.add("work", full("sk-old"));
    await unsaved.add("work", full("sk-new"));
    const before = fs.readFileSync(real.path);
    for (const adding of [
      () => real.add("work", full("sk-new"), { replace: false }),
      () => real.addFrom(unsaved, "work", { replace: false }),
    ]) {
      expect((await rejected(adding())).message).toBe("There is a connection 'work' already");
    }
    expect(fs.readFileSync(real.path)).toEqual(before);
    expect((await real.addFrom(unsaved, "work", { as: "eu", replace: false })).replaced).toBeNull();
  });

  test("keeps the id of the connection it replaces by `add`'s rules", async () => {
    const { connection: work } = await real.add("work", full("sk-old"));
    const { connection: me } = await real.add("me", subscribed("old", "old-refresh"));
    await unsaved.add("work", full("sk-new"));
    await unsaved.add("me", subscribed("new", "new-refresh"));
    await unsaved.add("other", subscribed("other", "other-refresh", "acct-2"));
    const replaced = async (name: string, as?: string) => {
      const { connection, keptId, keyChanged } = await real.addFrom(unsaved, name, { as });
      return [connection.id, keptId, keyChanged];
    };
    expect(await replaced("work")).toEqual([work.id, true, true]);
    expect(await replaced("me")).toEqual([me.id, true, false]);
    expect(held(real, "me")).toEqual(held(unsaved, "me"));
    expect(await replaced("other", "me")).toEqual([expect.not.stringContaining(me.id), false, false]);
  });

  test("waits for a refresh of the source in progress, and saves the tokens it got", async () => {
    const { connection } = await unsaved.add("me", subscribed("old", "old-refresh"));
    const [asked, answer] = [Promise.withResolvers<void>(), Promise.withResolvers<OAuthCredentials>()];
    const refreshed = unsaved.credentials(connection.id, {
      name: "me",
      refresh: () => {
        asked.resolve();
        return answer.promise;
      },
    });
    await asked.promise;
    let settled = false;
    const added = real.addFrom(new ConnectionStore(unsaved.path), "me").finally(() => {
      settled = true;
    });
    await realScheduler.sleep(250);
    expect([settled, fs.existsSync(real.path)]).toEqual([false, false]);
    const fresh = { accessToken: "new", refreshToken: "new-refresh", expiresAt: 4_000_000_000, accountId: "acct" };
    answer.resolve(new OAuthCredentials(fresh));
    await Promise.all([refreshed, added]);
    expect(held(real, "me")["credentials"]).toEqual({
      access_token: "new",
      refresh_token: "new-refresh",
      expires_at: 4_000_000_000,
      account_id: "acct",
    });
  });

  test("copies an expired login as it is, without refreshing it", async () => {
    await unsaved.add("me", subscribed("old", "old-refresh"));
    await real.addFrom(unsaved, "me");
    expect(held(real, "me")).toEqual(held(unsaved, "me"));
  });

  test.each(["real", "unsaved"])("a stop of the %s store's signal ends the wait for a refresh", async (which) => {
    const { connection } = await unsaved.add("me", subscribed("old", "old-refresh"));
    const lock = lockFile(`${unsaved.path}.${connection.id}.lock`, { private: true });
    try {
      const stop = new AbortController();
      const open = ({ path }: ConnectionStore, name: string) =>
        new ConnectionStore(path, name === which ? { signal: stop.signal } : {});
      const added = rejected(open(real, "real").addFrom(open(unsaved, "unsaved"), "me"));
      await realScheduler.sleep(150);
      const reason = new Error("stopped");
      stop.abort(reason);
      expect(await added).toBe(reason);
      // Stopped already, it touches neither store.
      expect(await rejected(open(real, "real").addFrom(open(unsaved, "unsaved"), "none"))).toBe(reason);
    } finally {
      lock.release();
    }
    expect(fs.existsSync(real.path)).toBe(false);
  });

  test.each([
    ["removed", () => new ConnectionStore(unsaved.path).remove("me")],
    [
      "replaced",
      () => new ConnectionStore(unsaved.path).add("me", subscribed("other", "other-refresh", "acct-2")),
    ],
  ])("fails when the connection is %s during the wait, and says nothing was saved", async (what, change) => {
    const { connection } = await unsaved.add("me", subscribed("old", "old-refresh"));
    const lock = lockFile(`${unsaved.path}.${connection.id}.lock`, { private: true });
    const added = rejected(real.addFrom(unsaved, "me"));
    try {
      await realScheduler.sleep(150);
      await change();
    } finally {
      lock.release();
    }
    const error = await added;
    expect([error.constructor, error.message]).toEqual([
      AuthError,
      `Connection 'me' was ${what} in the other store while it was being copied, so nothing was saved here; sign in again`,
    ]);
    expect(fs.existsSync(real.path)).toBe(false);
  });

  test("refuses a connection its provider can't use, as `add` does", async () => {
    await unsaved.add("work", { provider: "openai", credentials: new ApiKeyCredentials("sk-work"), model: "gpt" });
    // Only a hand edit makes one: Ollama takes no key.
    const edited = JSON.parse(fs.readFileSync(unsaved.path, "utf8"));
    edited.connections.work.provider = "ollama";
    fs.writeFileSync(unsaved.path, JSON.stringify({ ...edited, provider_defaults: {} }), { mode: 0o600 });
    expect((await rejected(real.addFrom(unsaved, "work"))).message).toBe(
      "This connection can't be saved: its provider can't use this credential or endpoint",
    );
    expect(fs.existsSync(real.path)).toBe(false);
  });

  test("refuses a name it can't find or save, its own store and anything but a store, writing nothing", async () => {
    const refusal = async (other: unknown, name: string, as?: string) => {
      const error = await rejected(real.addFrom(other as ConnectionStore, name, { as }));
      return [error.constructor.name, error.message];
    };
    expect(await refusal(unsaved, "work")).toEqual(["AuthError", "There is no connection 'work'"]);
    expect(fs.readdirSync(tmp)).toEqual([]);
    await unsaved.add("work", full());
    const files = fs.readdirSync(dirname(unsaved.path));
    expect((await refusal(unsaved, "work", "env:work"))[0]).toBe("AuthError");
    expect((await refusal(unsaved, "env:work"))[0]).toBe("AuthError");
    const own = "addFrom copies a connection of another store; `rename` gives this one's another name";
    await real.add("work", full());
    // Through a link above its folder too: the folder itself is never one.
    fs.symlinkSync(tmp, join(tmp, "link"));
    for (const path of [real.path, join(tmp, "link", "real", "auth.json")]) {
      expect(await refusal(new ConnectionStore(path), "work", "copy")).toEqual(["RangeError", own]);
    }
    expect(real.list().map(({ name }) => name)).toEqual(["work"]);
    for (const other of [unsaved.path, null, undefined, {}]) {
      expect((await refusal(other, "work"))[1]).toBe("addFrom takes the ConnectionStore to copy from");
    }
    expect([real.list().length, fs.readdirSync(dirname(unsaved.path))]).toEqual([1, files]);
  });
});

describe("a ConnectionStore's private-file rules", () => {
  let tmp: string;
  let folder: string;
  let file: string;

  /** A store at `path`. */
  const open = (path: string, options?: ConnectionStoreOptions) => new ConnectionStore(path, options);
  /** Save one openai key in `store`. */
  const edit = (store: ConnectionStore) =>
    store.add("work", { provider: "openai", credentials: new ApiKeyCredentials("sk-secret"), model: "m" });
  /** Run `body` with `fs[name]` replaced by what `replace` makes of the real one. */
  async function patched<K extends "openSync" | "readSync" | "fstatSync" | "renameSync">(
    name: K,
    replace: (real: (...args: unknown[]) => unknown) => (...args: unknown[]) => unknown,
    body: () => unknown,
  ): Promise<void> {
    const replacement = replace(fs[name] as never);
    const spy = spyOn(fs, name).mockImplementation(replacement as never);
    try {
      await body();
    } finally {
      spy.mockRestore();
    }
  }

  beforeEach(async () => {
    tmp = fs.mkdtempSync(join(tmpdir(), "yian-private-"));
    folder = join(tmp, "auth");
    file = join(folder, "auth.json");
    await edit(open(file));
  });

  afterEach(() => {
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  test("the folder, the file and its lock are private", () => {
    expect([mode(folder), mode(file), mode(`${file}.lock`)]).toEqual([0o700, 0o600, 0o600]);
  });

  /** The refusal of `part` (`at <file>` or `lock <file>`) that isn't a regular file with one link. */
  const regular = (part: string) =>
    `Credential storage ${part} must be a regular file with one link, not a symbolic link`;
  /** The refusal of `part` at `path` that others can read, and its chmod. */
  const exposed = (part: string, path: string, chmod: number) =>
    `Credential storage ${part} ${path} must be private to its owner; fix it with: chmod ${chmod} ${path}`;
  // Each spoils the store and returns the refusal, and whether a read meets it too: only edits lock.
  const unsafe: [string, () => [string, boolean]][] = [
    [
      "a file others can read",
      () => {
        fs.chmodSync(file, 0o644);
        return [exposed("at", file, 600), true];
      },
    ],
    [
      "a folder others can read",
      () => {
        fs.chmodSync(folder, 0o755);
        return [exposed("folder", folder, 700), true];
      },
    ],
    [
      "a file that is a symbolic link",
      () => {
        fs.renameSync(file, join(folder, "other.json"));
        fs.symlinkSync(join(folder, "other.json"), file);
        return [regular(`at ${file}`), true];
      },
    ],
    [
      "a folder that is a symbolic link",
      () => {
        fs.renameSync(folder, join(tmp, "real"));
        fs.symlinkSync(join(tmp, "real"), folder);
        return [`Credential storage folder ${folder} must be a folder, not a symbolic link or a file`, true];
      },
    ],
    [
      "a hard-linked file",
      () => {
        fs.linkSync(file, join(folder, "alias"));
        return [regular(`at ${file}`), true];
      },
    ],
    [
      "a lock others can read",
      () => {
        fs.chmodSync(`${file}.lock`, 0o644);
        return [exposed("lock", `${file}.lock`, 600), false];
      },
    ],
    [
      "a lock that is a folder",
      () => {
        fs.rmSync(`${file}.lock`);
        fs.mkdirSync(`${file}.lock`);
        return [`Credential storage lock ${file}.lock must be a regular file with one link, not a folder`, false];
      },
    ],
    [
      // The lock mechanism fails, not the lock's check.
      "a lock that isn't a lock file",
      () => {
        fs.writeFileSync(`${file}.lock`, "not a database", { mode: 0o600 });
        return ["Could not access private credential storage", false];
      },
    ],
    [
      "a lock that is a symbolic link",
      () => {
        fs.renameSync(`${file}.lock`, join(folder, "other.lock"));
        fs.symlinkSync(join(folder, "other.lock"), `${file}.lock`);
        return [regular(`lock ${file}.lock`), false];
      },
    ],
  ];
  for (const [label, spoil] of unsafe) {
    test(`refuses ${label}`, async () => {
      const raw = fs.readFileSync(file);
      const [message, reads] = spoil();
      if (reads) expect(thrown(() => open(file).read()).message).toBe(message);
      else open(file).read();
      const error = await rejected(edit(open(file)));
      expect(error).toBeInstanceOf(StorageError);
      expect(error.message).toBe(message);
      // Only fixing the file helps, so waiting and trying again doesn't.
      const { name, damaged, retryable, cause } = error as StorageError;
      expect([name, damaged, retryable, cause]).toEqual(["AuthError", false, false, undefined]);
      expect(fs.readFileSync(file)).toEqual(raw);
    });
  }

  test("refuses a named pipe at the file and a file at the folder", () => {
    fs.unlinkSync(file);
    execFileSync("mkfifo", ["-m", "600", file]);
    expect(thrown(() => open(file).read()).message).toBe(regular(`at ${file}`));
    fs.rmSync(folder, { recursive: true });
    fs.writeFileSync(folder, "", { mode: 0o600 });
    expect(thrown(() => open(file).read()).message).toBe(
      `Credential storage folder ${folder} must be a folder, not a symbolic link or a file`,
    );
  });

  test("a folder others can read is refused with no store in it, and for a delete", async () => {
    fs.chmodSync(folder, 0o755);
    const message = exposed("folder", folder, 700);
    expect((await rejected(open(file).delete())).message).toBe(message);
    expect(fs.existsSync(file)).toBe(true);
    fs.unlinkSync(file);
    expect(thrown(() => open(file).read()).message).toBe(message);
    expect((await rejected(edit(open(file)))).message).toBe(message);
    expect((await rejected(open(file).delete())).message).toBe(message);
    expect(fs.existsSync(file)).toBe(false);
  });

  test("a path the shell would split is quoted in the advice", async () => {
    const directory = join(tmp, "my auth");
    const path = join(directory, "auth.json");
    await edit(open(path));
    fs.writeFileSync(path, "not json");
    expect(thrown(() => open(path).read()).message).toContain(`--auth-file '${path}'\``);
    fs.chmodSync(directory, 0o755);
    expect(thrown(() => open(path).read()).message).toContain(`chmod 700 '${directory}'`);
  });

  test("a folder of another user says so, without a chmod", async () => {
    const spy = spyOn(process, "getuid").mockReturnValue(process.getuid!() + 1);
    try {
      const message =
        `Credential storage folder ${folder} belongs to another user; keep logins in a folder of your own, ` +
        "such as the default ~/.config/yian";
      expect(thrown(() => open(file).read()).message).toBe(message);
      expect((await rejected(edit(open(file)))).message).toBe(message);
    } finally {
      spy.mockRestore();
    }
  });

  for (const saved of [true, false]) {
    test(`a folder swapped during the open of a ${saved ? "saved" : "missing"} file is refused`, async () => {
      if (!saved) fs.unlinkSync(file);
      let swapped = false;
      const swap = (real: (...args: unknown[]) => unknown) => (...args: unknown[]) => {
        if (args[0] === file && !swapped) {
          swapped = true;
          fs.renameSync(folder, join(tmp, "moved"));
          fs.mkdirSync(folder, { mode: 0o700 });
          if (saved) fs.copyFileSync(join(tmp, "moved", "auth.json"), file);
        }
        return Reflect.apply(real, fs, args);
      };
      await patched("openSync", swap, () => {
        const error = thrown(() => open(file).read());
        expect(swapped).toBe(true);
        expect(error.message).toBe(`Credential storage folder ${folder} changed while in use; try again`);
        expect((error as StorageError).retryable).toBe(false);
      });
    });
  }

  test("a folder swapped before a sweep of sign-ins' folders keeps its own", async () => {
    const login = `${temporaryPrefix("auth.json")}login-aaaaaa`;
    for (const [round, call] of [
      (store: ConnectionStore) => makeLoginFolder(store),
      (store: ConnectionStore) => store.delete(),
    ].entries()) {
      let swapped = false;
      // Once the folder is checked.
      const swap = (real: (...args: unknown[]) => unknown) => (...args: unknown[]) => {
        const info = Reflect.apply(real, fs, args);
        if (!swapped) {
          swapped = true;
          fs.renameSync(folder, join(tmp, `moved-${round}`));
          fs.mkdirSync(join(folder, login), { recursive: true, mode: 0o700 });
          fs.lutimesSync(join(folder, login), 0, 0);
        }
        return info;
      };
      await patched("fstatSync", swap, async () => {
        const error = await rejected(Promise.resolve().then<unknown>(() => call(open(file))));
        expect([swapped, error.message]).toEqual([true, `Credential storage folder ${folder} changed while in use; try again`]);
      });
      expect(fs.readdirSync(folder)).toEqual([login]);
    }
  });

  test("a folder swapped before a write never receives the file", async () => {
    let swapped = false;
    // After the load's check of the folder, before the write makes its temporary.
    const swap = (real: (...args: unknown[]) => unknown) => (...args: unknown[]) => {
      if (!swapped) {
        swapped = true;
        fs.renameSync(folder, join(tmp, "moved"));
        fs.mkdirSync(folder, { mode: 0o700 });
      }
      return Reflect.apply(real, fs, args);
    };
    await patched("readSync", swap, async () => {
      const error = await rejected(open(file).remove("work"));
      expect(swapped).toBe(true);
      expect(error.message).toBe(`Credential storage folder ${folder} changed while in use; try again`);
    });
    expect(fs.readdirSync(folder).filter((name) => name !== "auth.json.lock")).toEqual([]);
    expect(open(join(tmp, "moved", "auth.json")).get("work")).not.toBeNull();
  });

  test("a read holds one whole file while another save replaces it", async () => {
    const before = open(file).get("work");
    const fd = fs.openSync(file, "r");
    await edit(open(file));
    await open(file).remove("work");
    expect(fs.fstatSync(fd).nlink).toBe(0);
    let handed = false;
    const hand = (real: (...args: unknown[]) => unknown) => (...args: unknown[]) => {
      if (args[0] !== file) return Reflect.apply(real, fs, args);
      handed = true;
      return fd;
    };
    try {
      await patched("openSync", hand, () => expect(open(file).get("work")).toEqual(before));
    } finally {
      // The store closes the descriptor it was handed.
      if (!handed) fs.closeSync(fd);
    }
    expect([handed, open(file).get("work")]).toEqual([true, null]);
  });

  test("a file that grew after its status was read is read whole, up to the size limit", async () => {
    // Every status reports one byte.
    const shrink = (real: (...args: unknown[]) => unknown) => (...args: unknown[]) => {
      const info = Reflect.apply(real, fs, args) as fs.BigIntStats;
      return info.isFile() ? Object.assign(Object.create(info), { size: 1n }) : info;
    };
    await patched("fstatSync", shrink, () => {
      expect(open(file).get("work")).not.toBeNull();
      install({ ...BUILTIN, maxAuthStoreBytes: fs.statSync(file).size - 1 });
      try {
        expect(() => open(file).read()).toThrow("exceeds its size limit");
      } finally {
        install(BUILTIN);
      }
    });
  });

  test("a long file name saves, as the temporary's name doesn't grow with it", async () => {
    for (const length of [217, 250]) {
      const path = join(folder, "a".repeat(length));
      await edit(open(path));
      expect(mode(path)).toBe(0o600);
    }
  });

  test("a file over the size limit is refused", () => {
    install({ ...BUILTIN, maxAuthStoreBytes: fs.statSync(file).size - 1 });
    try {
      expect(thrown(() => open(file).read()).message).toStartWith(
        `Credential storage at ${file} exceeds its size limit; restore it, or `,
      );
    } finally {
      install(BUILTIN);
    }
  });

  const locked: [string, (store: ConnectionStore) => Promise<unknown>][] = [
    ["an edit", edit],
    ["a delete", (store) => store.delete()],
  ];
  for (const [label, call] of locked) {
    test(`${label} waits for the lock up to its timeout or its stop, while a read takes no lock`, async () => {
      const raw = fs.readFileSync(file);
      const scheduler = virtualScheduler(1_000_000);
      const stop = new AbortController();
      const reason = new Error("stopped");
      const holder = lockFile(`${file}.lock`);
      try {
        open(file).read();
        const error = await rejected(call(open(file, { scheduler, lockTimeoutMs: 500 })));
        expect(error.message).toBe("Timed out waiting for credential storage");
        expect((error as StorageError).retryable).toBe(true);
        expect(scheduler.now()).toBe(1_000_300);
        void scheduler.sleep(200).then(() => stop.abort(reason));
        expect(await rejected(call(open(file, { scheduler, signal: stop.signal })))).toBe(reason);
        expect(scheduler.now()).toBe(1_000_500);
        expect(fs.readFileSync(file)).toEqual(raw);
        // Released between two polls, it goes to the next one.
        void scheduler.sleep(250).then(() => holder.release());
        await call(open(file, { scheduler }));
        expect(scheduler.now()).toBe(1_000_800);
      } finally {
        holder.release();
      }
    });
  }

  test("a delete removes a link without following it, needs no lock file, and makes none in an empty folder", async () => {
    const other = join(folder, "other.json");
    fs.renameSync(file, other);
    fs.symlinkSync(other, file);
    fs.unlinkSync(`${file}.lock`);
    expect(await open(file).delete()).toEqual({ removed: "link", signIns: 0 });
    expect(fs.readdirSync(folder).sort()).toEqual(["auth.json.lock", "other.json"]);
    // The lock file alone, then a file.
    expect(await open(file).delete()).toEqual({ removed: null, signIns: 0 });
    fs.renameSync(other, file);
    expect(await open(file).delete()).toEqual({ removed: "file", signIns: 0 });
    const empty = join(tmp, "empty");
    fs.mkdirSync(empty, { mode: 0o700 });
    expect(await open(join(empty, "auth.json")).delete()).toEqual({ removed: null, signIns: 0 });
    expect(fs.readdirSync(empty)).toEqual([]);
    expect(await open(join(tmp, "missing", "auth.json")).delete()).toEqual({ removed: null, signIns: 0 });
  });

  test("an aborted signal stops a read, an edit and a delete before they touch storage", async () => {
    const controller = new AbortController();
    const reason = new Error("stopped");
    controller.abort(reason);
    const path = join(tmp, "missing", "auth.json");
    expect(thrown(() => open(path, { signal: controller.signal }).read())).toBe(reason);
    expect(await rejected(edit(open(path, { signal: controller.signal })))).toBe(reason);
    expect(fs.existsSync(join(tmp, "missing"))).toBe(false);
    expect(await rejected(open(file, { signal: controller.signal }).delete())).toBe(reason);
    expect(fs.existsSync(file)).toBe(true);
  });

  test("a failed rename keeps the previous file and leaves no temporary", async () => {
    const raw = fs.readFileSync(file);
    const fail = () => () => {
      throw Object.assign(new Error("sk-secret"), { code: "EIO" });
    };
    await patched("renameSync", fail, async () => {
      const error = await rejected(edit(open(file)));
      expect([error.message, error.cause]).toEqual(["Could not access private credential storage", undefined]);
    });
    expect(fs.readFileSync(file)).toEqual(raw);
    expect(fs.readdirSync(folder).filter((name) => name.startsWith(".auth-"))).toEqual([]);
  });

  test("bad timings are refused", () => {
    for (const lockTimeoutMs of [Number.NaN, Number.POSITIVE_INFINITY, 0]) {
      expect(() => open(file, { lockTimeoutMs })).toThrow(new RangeError("Invalid credential-store timing"));
    }
    for (const refreshMarginMs of [Number.NaN, Number.POSITIVE_INFINITY, -1]) {
      expect(() => open(file, { refreshMarginMs })).toThrow(new RangeError("Invalid credential-store timing"));
    }
  });

  test("the default path comes from the given environment only", () => {
    const path = (values: Record<string, string>, given: string | null = null) =>
      new ConnectionStore(given, { env: (name) => values[name] }).path;
    const home = join(tmp, "home");
    const config = { HOME: home, XDG_CONFIG_HOME: join(tmp, "config"), CODEX_HOME: join(tmp, "native") };
    expect(path(config)).toBe(join(tmp, "config", "yian", "auth.json"));
    expect(path({ ...config, YIAN_AUTH_FILE: "" })).toBe(join(tmp, "config", "yian", "auth.json"));
    expect(path({ ...config, YIAN_AUTH_FILE: join(tmp, "tokens.json") })).toBe(join(tmp, "tokens.json"));
    expect(path({ HOME: home, XDG_CONFIG_HOME: "" })).toBe(join(home, ".config", "yian", "auth.json"));
    expect(path({ HOME: home, YIAN_AUTH_FILE: "~/x/../tokens.json" })).toBe(join(home, "tokens.json"));
    expect(path({ HOME: home }, "~")).toBe(home);
    expect(path({ HOME: home }, "~x")).toBe(join(process.cwd(), "~x"));
    expect(fs.readdirSync(tmp)).toEqual(["auth"]);
  });
});

/** A request a local server received. */
interface Received {
  method: string;
  headers: http.IncomingHttpHeaders;
  body: string;
}

/** A local HTTP server on 127.0.0.1. */
interface LocalServer {
  url: string;
  received: Received[];
  close(): Promise<void>;
}

/** Start a server on 127.0.0.1 that records each request, then lets `handle` answer it. */
async function localServer(handle: (res: http.ServerResponse, received: Received) => void): Promise<LocalServer> {
  const received: Received[] = [];
  const server = http.createServer((req, res) => {
    let body = "";
    req.setEncoding("utf8");
    req.on("data", (chunk: string) => (body += chunk));
    req.on("end", () => {
      const each = { method: req.method!, headers: req.headers, body };
      received.push(each);
      handle(res, each);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}/`,
    received,
    async close() {
      server.closeAllConnections();
      await new Promise((resolve) => server.close(resolve));
    },
  };
}

describe("request", () => {
  for (const status of [200, 401, 302]) {
    test(`builtin http decodes responses and never follows redirects: ${status}`, async () => {
      const body = '{"data":[{"id":"gpt-test"}]}';
      const server = await localServer((res) => {
        res.writeHead(status, { location: `${server.url}redirected`, "content-length": body.length });
        res.end(body);
      });
      try {
        const response = await request("GET", server.url, { headers: {}, timeoutMs: 1000 });
        expect(response).toBeInstanceOf(HttpResponse);
        expect(response.status).toBe(status);
        // A 3xx body is cancelled unread, and no caller reads a non-2xx body.
        expect(response.data).toEqual(status === 302 ? null : { data: [{ id: "gpt-test" }] });
        expect(server.received).toHaveLength(1);
        expect(server.received[0]!.method).toBe("GET");
      } finally {
        await server.close();
      }
    });
  }

  test("integers in data are bigints", async () => {
    const server = await localServer((res) => {
      res.writeHead(200);
      res.end('{"expires_in": 3600, "ratio": 1.5}');
    });
    try {
      const response = await request("GET", server.url, { headers: {}, timeoutMs: 1000 });
      expect(response.data).toEqual({ expires_in: 3600n, ratio: 1.5 });
    } finally {
      await server.close();
    }
  });

  test("a non-JSON body gives null data and keeps the status", async () => {
    const server = await localServer((res) => {
      res.writeHead(500);
      res.end("<html>oops</html>");
    });
    try {
      const response = await request("GET", server.url, { headers: {}, timeoutMs: 1000 });
      expect(response.status).toBe(500);
      expect(response.data).toBeNull();
    } finally {
      await server.close();
    }
  });

  for (const [bodyLimit, fits] of [
    [1024, false],
    [4096, true],
  ] as const) {
    test(`builtin http body limit raises a protocol error: ${bodyLimit}`, async () => {
      const body = JSON.stringify({ pad: "x".repeat(2048) });
      const server = await localServer((res) => res.end(body));
      try {
        const sent = request("GET", server.url, { headers: {}, timeoutMs: 2000, bodyLimit });
        if (fits) {
          expect((await sent).data).toEqual({ pad: "x".repeat(2048) });
        } else {
          const error = await rejected(sent);
          expect(error).toBeInstanceOf(ProviderError);
          expect((error as ProviderError).kind).toBe("protocol");
          expect(error.message).toBe("HTTP response is larger than 1024 bytes");
        }
      } finally {
        await server.close();
      }
    });
  }

  test("jsonBody is sent as JSON and form as urlencoded text", async () => {
    const server = await localServer((res, received) => {
      res.setHeader("content-type", "application/json");
      res.end(JSON.stringify({ method: received.method, type: received.headers["content-type"], body: received.body }));
    });
    try {
      const json = await request("POST", server.url, {
        headers: { "Content-Type": "application/json" },
        timeoutMs: 1000,
        jsonBody: { client_id: "app", scope: "a b" },
      });
      expect(json.data).toEqual({
        method: "POST",
        type: "application/json",
        body: '{"client_id":"app","scope":"a b"}',
      });
      const form = await request("POST", server.url, {
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        timeoutMs: 1000,
        form: { grant_type: "refresh_token", scope: "a b&c" },
      });
      expect(form.data).toEqual({
        method: "POST",
        type: "application/x-www-form-urlencoded",
        body: "grant_type=refresh_token&scope=a+b%26c",
      });
    } finally {
      await server.close();
    }
  });

  test("builtin http deadline raises a timeout error", async () => {
    const server = await localServer(() => {});
    try {
      const start = Date.now();
      const error = await rejected(
        request("GET", server.url, { headers: {}, timeoutMs: 100, scheduler: realScheduler }),
      );
      expect(error).toBeInstanceOf(ProviderError);
      expect((error as ProviderError).kind).toBe("timeout");
      expect(Date.now() - start).toBeLessThan(1000);
    } finally {
      await server.close();
    }
  });

  test("a caller abort mid-request rejects with the abort reason", async () => {
    const controller = new AbortController();
    const reason = new Error("stopped by host");
    const server = await localServer(() => controller.abort(reason));
    try {
      const error = await rejected(
        request("GET", server.url, { headers: {}, timeoutMs: 5000, signal: controller.signal }),
      );
      expect(error).toBe(reason);
      expect(server.received).toHaveLength(1);
    } finally {
      await server.close();
    }
  });

  test("HttpResponse keeps its data out of inspection", () => {
    const response = new HttpResponse(200, { access_token: "secret-token" });
    expect(response.status).toBe(200);
    expect(response.data).toEqual({ access_token: "secret-token" });
    expect(Object.isFrozen(response)).toBe(true);
    for (const text of [JSON.stringify(response), String(response), inspect(response)]) {
      expect(text).not.toContain("secret-token");
    }
    expect(JSON.stringify(response)).toBe('{"status":200}');
  });
});

/** An unsigned JWT whose payload names `account` in OpenAI's auth claim, plus `claims`. */
function jwt(account: string | null = "account-test", claims: Record<string, unknown> = {}): string {
  const value = { "https://api.openai.com/auth": { chatgpt_account_id: account }, ...claims };
  return `header.${Buffer.from(JSON.stringify(value)).toString("base64url")}.signature`;
}

/** A token endpoint payload for `account`, with integers as `bigint`s as `request` decodes them. */
function tokens(account = "account-test", overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return { access_token: jwt(account), refresh_token: "refresh-secret", expires_in: 3600n, ...overrides };
}

/** A fake `AuthRequest` that records each call and replies from a queue. */
class FakeHttp {
  readonly calls: [string, string, Parameters<AuthRequest>[2]][] = [];
  /** The clock reading at each call, when `clock` is set. */
  readonly times: number[] = [];
  clock: Scheduler | undefined;
  readonly #responses: unknown[];

  constructor(...responses: unknown[]) {
    this.#responses = responses;
  }

  readonly request: AuthRequest = async (method, url, options) => {
    this.calls.push([method, url, options]);
    if (this.clock) this.times.push(this.clock.now());
    return this.#responses.shift() as HttpResponse;
  };
}

/** Return a never-settling promise, like a host that never answers. */
function never(): Promise<never> {
  return new Promise(() => {});
}

/** An `awaitCallback` answering with the state sent in `urls[0]`, then `&` and `query`. */
function callbackWith(urls: string[], query: string): (redirectUri: string) => string {
  return (redirectUri) => redirectUri + "?state=" + new URL(urls[0]!).searchParams.get("state") + "&" + query;
}

const GATEWAY = "gw-SENTINEL-token-9876";
const ORG = "org-SENTINEL-1234";
const PROJECT = "proj_SENTINEL-5678";

/** Check the error and its cause chain for every setting value. */
function assertNoSettings(error: unknown): void {
  for (let link = error; link !== undefined; link = (link as Error).cause) {
    const texts = [String(link), (link as Error).message, (link as Error).stack ?? "", inspect(link)];
    for (const value of [GATEWAY, ORG, PROJECT]) {
      for (const text of texts) expect(text).not.toContain(value);
    }
  }
}

const OLD = () =>
  new OAuthCredentials({
    accessToken: "old",
    refreshToken: "old-refresh",
    expiresAt: 1000,
    accountId: "acct",
    residency: "eu",
  });
const SUBSCRIPTION = () =>
  new OAuthCredentials({ accessToken: "access", refreshToken: "refresh", expiresAt: 9000, accountId: "acct" });

describe("OpenAIAuth", () => {
  test("device protocol uses JSON polls and server PKCE", async () => {
    const scheduler = virtualScheduler(1_000_000);
    const http = new FakeHttp(
      new HttpResponse(200, { device_auth_id: "device-id", user_code: "ABC-DEF", interval: "2" }),
      new HttpResponse(403, { error: "pending" }),
      new HttpResponse(404, {}),
      new HttpResponse(200, { authorization_code: "auth-code", code_verifier: "server-verifier" }),
      new HttpResponse(200, tokens()),
    );
    const display: [string, string][] = [];
    const auth = new OpenAIAuth({ request: http.request, scheduler });
    const credentials = await auth.deviceLogin((url, code) => void display.push([url, code]));
    expect(display).toEqual([["https://auth.openai.com/codex/device", "ABC-DEF"]]);
    expect(credentials.accountId).toBe("account-test");
    expect(credentials.expiresAt).toBe(scheduler.now() / 1000 + 3600);
    expect(scheduler.now()).toBe(1_004_000);
    expect(http.calls[0]![2].jsonBody).toEqual({ client_id: "app_EMoamEEZ73f0CkXaXp7hrann" });
    expect(http.calls[1]![2].jsonBody).toEqual({ device_auth_id: "device-id", user_code: "ABC-DEF" });
    expect(http.calls.at(-1)![2].form).toEqual({
      grant_type: "authorization_code",
      code: "auth-code",
      code_verifier: "server-verifier",
      client_id: "app_EMoamEEZ73f0CkXaXp7hrann",
      redirect_uri: "https://auth.openai.com/deviceauth/callback",
    });
    expect(http.calls.map(([method, url]) => [method, url])).toEqual([
      ["POST", "https://auth.openai.com/api/accounts/deviceauth/usercode"],
      ["POST", "https://auth.openai.com/api/accounts/deviceauth/token"],
      ["POST", "https://auth.openai.com/api/accounts/deviceauth/token"],
      ["POST", "https://auth.openai.com/api/accounts/deviceauth/token"],
      ["POST", "https://auth.openai.com/oauth/token"],
    ]);
    expect(http.calls[0]![2].headers).toEqual({ "User-Agent": USER_AGENT, "Content-Type": "application/json" });
    expect(http.calls.at(-1)![2].headers).toEqual({
      "User-Agent": USER_AGENT,
      "Content-Type": "application/x-www-form-urlencoded",
    });
    expect(http.calls[0]![2].timeoutMs).toBe(30_000);
    expect(inspect(credentials)).not.toContain("refresh-secret");
  });

  test("browser login validates state and uses PKCE", async () => {
    const http = new FakeHttp(new HttpResponse(200, tokens()));
    const urls: string[] = [];
    const auth = new OpenAIAuth({ request: http.request });
    const credentials = await auth.browserLogin((url) => void urls.push(url), {
      awaitCallback: callbackWith(urls, "code=browser-code"),
    });
    const url = new URL(urls[0]!);
    expect(url.origin + url.pathname).toBe("https://auth.openai.com/oauth/authorize");
    const query = url.searchParams;
    expect([...query.keys()]).toEqual([
      "response_type",
      "client_id",
      "redirect_uri",
      "scope",
      "code_challenge",
      "code_challenge_method",
      "id_token_add_organizations",
      "codex_cli_simplified_flow",
      "state",
      "originator",
    ]);
    const form = http.calls[0]![2].form!;
    const verifier = form.code_verifier!;
    expect(query.get("code_challenge")).toBe(createHash("sha256").update(verifier).digest("base64url"));
    expect(query.get("code_challenge_method")).toBe("S256");
    expect(query.get("redirect_uri")).toBe("http://localhost:1455/auth/callback");
    expect(query.get("scope")).toBe("openid profile email offline_access");
    expect(query.get("client_id")).toBe("app_EMoamEEZ73f0CkXaXp7hrann");
    expect(query.get("originator")).toBe("yian");
    expect(query.get("state")).toMatch(/^[A-Za-z0-9_-]{43}$/);
    expect(verifier).toMatch(/^[A-Za-z0-9_-]{43}$/);
    expect(form).toEqual({
      grant_type: "authorization_code",
      code: "browser-code",
      code_verifier: verifier,
      client_id: "app_EMoamEEZ73f0CkXaXp7hrann",
      redirect_uri: "http://localhost:1455/auth/callback",
    });
    expect(credentials.accountId).toBe("account-test");
  });

  test("browser state mismatch never exchanges the code", async () => {
    const http = new FakeHttp();
    const error = await rejected(
      new OpenAIAuth({ request: http.request }).browserLogin(() => {}, {
        awaitCallback: (uri) => uri + "?code=secret-code&state=wrong",
      }),
    );
    expect(error).toBeInstanceOf(AuthError);
    expect(error.message).toMatch(/state/);
    expect(http.calls).toEqual([]);
  });

  const REDIRECT = "http://localhost:1455/auth/callback";
  // Each row turns the valid callback URL (the redirect URI with the sent state) into the result.
  const invalidCallbacks: [string, (valid: string) => unknown, string][] = [
    ["state=bad", () => REDIRECT + "?state=bad&code=c", "OpenAI login state did not match"],
    [
      "state=bad&state=also-bad",
      () => REDIRECT + "?state=bad&state=also-bad&code=c",
      "OpenAI login state did not match",
    ],
    ["a doubled ?", (valid) => valid.replace("?", "??") + "&code=c", "OpenAI login state did not match"],
    ["error=denied", (valid) => valid + "&error=denied", "OpenAI browser authorization was denied"],
    [
      "code=one&code=two",
      (valid) => valid + "&code=one&code=two",
      "OpenAI callback did not include an authorization code",
    ],
    ["empty code", (valid) => valid + "&code=", "OpenAI callback did not include an authorization code"],
    ["no code", (valid) => valid + "&other=1", "OpenAI callback did not include an authorization code"],
    [
      "another host",
      (valid) => valid.replace("localhost", "127.0.0.1") + "&code=c",
      "OpenAI returned an invalid callback location",
    ],
    [
      "another scheme",
      (valid) => valid.replace("http:", "https:") + "&code=c",
      "OpenAI returned an invalid callback location",
    ],
    [
      "another path",
      (valid) => valid.replace("/auth/callback", "/auth/callbackx") + "&code=c",
      "OpenAI returned an invalid callback location",
    ],
    ["null", () => null, "OpenAI returned an invalid browser callback"],
    ["0", () => 0, "OpenAI returned an invalid browser callback"],
  ];
  for (const [label, result, message] of invalidCallbacks) {
    test(`browser callback rejects invalid or denied responses: ${label}`, async () => {
      const http = new FakeHttp();
      const urls: string[] = [];
      const awaitCallback = (uri: string) => result(uri + "?state=" + new URL(urls[0]!).searchParams.get("state"));
      const error = await rejected(
        new OpenAIAuth({ request: http.request }).browserLogin((url) => void urls.push(url), {
          awaitCallback: awaitCallback as (uri: string) => string,
        }),
      );
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe(message);
      expect(http.calls).toEqual([]);
    });
  }

  test("refresh preserves missing metadata and rejects an account switch", async () => {
    const http = new FakeHttp(new HttpResponse(200, { access_token: "new", expires_in: 3600 }));
    const auth = new OpenAIAuth({ request: http.request, scheduler: virtualScheduler(1_000_000) });
    const updated = await auth.refresh(OLD());
    expect(updated).toBeInstanceOf(OAuthCredentials);
    const { accessToken, refreshToken, expiresAt, accountId, residency } = updated;
    const fields = [accessToken, refreshToken, expiresAt, accountId, residency];
    expect(fields).toEqual(["new", "old-refresh", 4600, "acct", "eu"]);
    expect(http.calls[0]![2].form).toEqual({
      grant_type: "refresh_token",
      refresh_token: "old-refresh",
      client_id: "app_EMoamEEZ73f0CkXaXp7hrann",
    });
    expect(http.calls[0]![1]).toBe("https://auth.openai.com/oauth/token");
    const error = await rejected(
      new OpenAIAuth({ request: new FakeHttp(new HttpResponse(200, tokens("different"))).request }).refresh(OLD()),
    );
    expect(error).toBeInstanceOf(AuthError);
    expect(error.message).toMatch(/account/);
  });

  const refusedRefreshes: [string, HttpResponse, string][] = [
    [
      "an OAuth error string",
      new HttpResponse(400, { error: "invalid_grant", error_description: "token old-refresh was revoked" }),
      "OpenAI authentication request failed (HTTP 400, invalid_grant); sign in again",
    ],
    [
      "an error record's code",
      new HttpResponse(401, { error: { code: "refresh_token_expired", message: "old-refresh expired" } }),
      "OpenAI authentication request failed (HTTP 401, refresh_token_expired); sign in again",
    ],
    [
      "a known code that leaves the grant usable",
      new HttpResponse(400, { error: "invalid_scope" }),
      "OpenAI authentication request failed (HTTP 400, invalid_scope)",
    ],
    [
      "a code off the known list",
      new HttpResponse(400, { error: "old-refresh" }),
      "OpenAI authentication request failed (HTTP 400)",
    ],
    ["no body", new HttpResponse(502, null), "OpenAI authentication request failed (HTTP 502)"],
  ];
  for (const [label, response, message] of refusedRefreshes) {
    test(`a refused refresh names the token endpoint's error code: ${label}`, async () => {
      const error = await rejected(new OpenAIAuth({ request: new FakeHttp(response).request }).refresh(OLD()));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe(message);
      expect((error as AuthError).status).toBe(response.status);
      expect(error.cause).toBeUndefined();
    });
  }

  const invalidExpiries: [string, unknown][] = [
    ["10n ** 1000n", 10n ** 1000n],
    ["NaN", NaN],
    ["Infinity", Infinity],
    ["true", true],
    ['{"$float": "inf"}', { $float: "inf" }],
    ["a string", "3600"],
    ["null", null],
    ["0", 0n],
    ["-1", -1n],
  ];
  for (const [label, expiry] of invalidExpiries) {
    test(`an invalid expiry is rejected: ${label}`, async () => {
      const http = new FakeHttp(new HttpResponse(200, tokens("account-test", { expires_in: expiry })));
      const previous = new OAuthCredentials({
        accessToken: "old",
        refreshToken: "refresh",
        expiresAt: 1000,
        accountId: "account-test",
      });
      const error = await rejected(new OpenAIAuth({ request: http.request }).refresh(previous));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe("OpenAI returned invalid credential expiry");
    });
  }

  describe("account metadata", () => {
    /** Refresh `OLD()` with `data`. */
    function refreshWith(data: Record<string, unknown>): Promise<OAuthCredentials> {
      return new OpenAIAuth({ request: new FakeHttp(new HttpResponse(200, data)).request }).refresh(OLD());
    }

    test("an id token and access token naming different accounts are refused", async () => {
      const error = await rejected(refreshWith(tokens("acct", { id_token: jwt("other") })));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe("OpenAI refresh changed account identity");
    });

    test("a non-text account is refused", async () => {
      for (const token of [jwt(""), jwt("acct", { chatgpt_account_id: 5 })]) {
        const error = await rejected(refreshWith({ access_token: token, expires_in: 3600n }));
        expect(error).toBeInstanceOf(AuthError);
        expect(error.message).toBe("OpenAI returned invalid account metadata");
      }
    });

    test("a top-level account wins over the auth claim", async () => {
      const result = await refreshWith({ access_token: jwt("other", { chatgpt_account_id: "acct" }) });
      expect(result.accountId).toBe("acct");
    });

    test("organizations[0].id is used only when both chatgpt ids are absent", async () => {
      const fallback = await refreshWith({ access_token: jwt(null, { organizations: [{ id: "acct" }] }) });
      expect(fallback.accountId).toBe("acct");
      const ignored = await refreshWith({ access_token: jwt("acct", { organizations: [{ id: "org-other" }] }) });
      expect(ignored.accountId).toBe("acct");
      const other = jwt(null, { organizations: [{ id: "org-other" }] });
      const switched = await rejected(refreshWith({ access_token: other }));
      expect(switched.message).toBe("OpenAI refresh changed account identity");
    });

    test("residency is read from either claim and no_constraint clears it", async () => {
      const cleared = await refreshWith({ access_token: jwt("acct", { chatgpt_compute_residency: "no_constraint" }) });
      expect(cleared.residency).toBeNull();
      const auth = { chatgpt_account_id: "acct", chatgpt_compute_residency: "us" };
      const fromAuth = await refreshWith({ access_token: jwt(null, { "https://api.openai.com/auth": auth }) });
      expect(fromAuth.residency).toBe("us");
      const kept = await refreshWith({ access_token: jwt("acct") });
      expect(kept.residency).toBe("eu");
    });

    test("tokens that aren't JWTs keep the previous account on refresh and fail a login", async () => {
      const kept = await refreshWith({ access_token: "opaque.token", refresh_token: "r2" });
      expect(kept.accountId).toBe("acct");
      expect(kept.refreshToken).toBe("r2");
      const urls: string[] = [];
      const http = new FakeHttp(new HttpResponse(200, { access_token: "opaque", refresh_token: "r" }));
      const error = await rejected(
        new OpenAIAuth({ request: http.request }).browserLogin((url) => void urls.push(url), {
          awaitCallback: callbackWith(urls, "code=c"),
        }),
      );
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe("Invalid subscription credentials");
    });
  });

  test("API key validation lists models through the official endpoint", async () => {
    const data = [{ id: "z-model" }, { id: "a-model" }, { id: "z-model" }];
    const http = new FakeHttp(new HttpResponse(200, { data }));
    const models = await new OpenAIAuth({ request: http.request }).apiModels(new ApiKeyCredentials("secret"));
    expect(models).toEqual(["a-model", "z-model"]);
    expect(Object.isFrozen(models)).toBe(true);
    expect(http.calls[0]!.slice(0, 2)).toEqual(["GET", "https://api.openai.com/v1/models"]);
    expect(http.calls[0]![2].headers.Authorization).toBe("Bearer secret");
  });

  test("API key validation sends organization, project and headers", async () => {
    const http = new FakeHttp(new HttpResponse(200, { data: [{ id: "m" }] }));
    const credentials = new ApiKeyCredentials("secret", { "X-Gateway": GATEWAY });
    const auth = new OpenAIAuth({ request: http.request });
    expect(await auth.apiModels(credentials, { organization: ORG, project: PROJECT })).toEqual(["m"]);
    expect(http.calls[0]![2].headers).toEqual({
      "User-Agent": USER_AGENT,
      "X-Gateway": GATEWAY,
      "OpenAI-Organization": ORG,
      "OpenAI-Project": PROJECT,
      Authorization: "Bearer secret",
    });
  });

  test("API key validation lists models at the given endpoint and never at OpenAI's host", async () => {
    const http = new FakeHttp(new HttpResponse(200, { data: [{ id: "gateway-model" }] }));
    const credentials = new ApiKeyCredentials("secret", { "X-Gateway": GATEWAY });
    const auth = new OpenAIAuth({ request: http.request });
    const models = await auth.apiModels(credentials, { endpoint: "https://gateway.example.com/v1/" });
    expect(models).toEqual(["gateway-model"]);
    expect(http.calls.map((call) => call.slice(0, 2))).toEqual([["GET", "https://gateway.example.com/v1/models"]]);
    expect(http.calls[0]![2].headers).toMatchObject({ Authorization: "Bearer secret", "X-Gateway": GATEWAY });
  });

  const invalidEndpoints: [string, unknown][] = [
    ["credentials", "https://user:pw@gateway.example.com/v1"],
    ["query", "https://gateway.example.com/v1?x=1"],
    ["scheme", "ftp://gateway.example.com/v1"],
    ["not a URL", "gateway.example.com"],
    ["empty", ""],
    ["number", 5],
  ];
  for (const [label, endpoint] of invalidEndpoints) {
    test(`an invalid endpoint is refused before the key is sent anywhere: ${label}`, async () => {
      const http = new FakeHttp();
      const auth = new OpenAIAuth({ request: http.request });
      const error = await rejected(auth.apiModels(new ApiKeyCredentials("secret"), { endpoint }));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toStartWith("Invalid OPENAI_BASE_URL: base_url ");
      expect(error.message).not.toContain("secret");
      expect(http.calls).toEqual([]);
    });
  }

  test("an organization mismatch is an HTTP error without values", async () => {
    const body = { error: { code: "mismatched_organization", message: `${ORG} ${PROJECT}` } };
    const http = new FakeHttp(new HttpResponse(401, body));
    const credentials = new ApiKeyCredentials("secret", { "X-Gateway": GATEWAY });
    const error = await rejected(
      new OpenAIAuth({ request: http.request }).apiModels(credentials, { organization: ORG, project: PROJECT }),
    );
    expect(error).toBeInstanceOf(AuthError);
    expect(error.message).toBe("OpenAI authentication request failed (HTTP 401)");
    expect((error as AuthError).status).toBe(401);
    assertNoSettings(error);
    expect(http.calls).toHaveLength(1);
  });

  const invalidSettings: [string, ApiKeyCredentials, { organization?: unknown; project?: unknown }][] = [
    ["organization with a space", new ApiKeyCredentials("secret"), { organization: ORG + " x" }],
    ["empty project", new ApiKeyCredentials("secret"), { project: "" }],
    ["number organization", new ApiKeyCredentials("secret"), { organization: 5 }],
    // OpenAI takes these through organization / project, not as headers.
    ["OpenAI-Organization header", new ApiKeyCredentials("secret", { "OpenAI-Organization": ORG }), {}],
    ["openai-project header", new ApiKeyCredentials("secret", { "openai-project": PROJECT }), {}],
  ];
  for (const [label, credentials, settings] of invalidSettings) {
    test(`invalid connection settings are refused before any request: ${label}`, async () => {
      const http = new FakeHttp();
      const error = await rejected(new OpenAIAuth({ request: http.request }).apiModels(credentials, settings));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toStartWith("Invalid OpenAI connection settings");
      expect(error.cause).toBeUndefined();
      assertNoSettings(error);
      expect(http.calls).toEqual([]);
    });
  }

  test("a transport error never echoes connection settings or chains its cause", async () => {
    const broken: AuthRequest = () => {
      throw new Error(`${GATEWAY} ${ORG} ${PROJECT} sensitive-token-in-url`);
    };
    const credentials = new ApiKeyCredentials("secret", { "X-Gateway": GATEWAY });
    const auth = new OpenAIAuth({ request: broken });
    const error = await rejected(auth.apiModels(credentials, { organization: ORG, project: PROJECT }));
    expect(error).toBeInstanceOf(AuthError);
    expect(error.message).toBe("OpenAI authentication request failed");
    expect(error.cause).toBeUndefined();
    assertNoSettings(error);
    expect(error.stack).not.toContain("sensitive");
    const asyncError = await rejected(
      new OpenAIAuth({ request: async () => Promise.reject(new Error("sensitive-token-in-url")) }).apiModels(
        new ApiKeyCredentials("key"),
      ),
    );
    expect(asyncError.message).toBe("OpenAI authentication request failed");
    expect(asyncError.cause).toBeUndefined();
  });

  const transportKinds: [ProviderError, string][] = [
    [new ProviderError("timeout", "HTTP request failed (timeout): sensitive"), "timed out"],
    [new ProviderError("connection", "HTTP request failed (connection): sensitive"), "could not connect"],
    [new ProviderError("protocol", "HTTP response is larger than 10 bytes: sensitive"), "reply too large"],
  ];
  for (const [transport, words] of transportKinds) {
    test(`a transport failure keeps its kind but not its text: ${transport.kind}`, async () => {
      const auth = new OpenAIAuth({ request: async () => Promise.reject(transport) });
      const error = await rejected(auth.apiModels(new ApiKeyCredentials("key")));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe(`OpenAI authentication request failed (${words})`);
      expect(error.cause).toBeUndefined();
      expect(error.stack).not.toContain("sensitive");
    });
  }

  test("the subscription catalog uses account routing and visibility order", async () => {
    const http = new FakeHttp(
      new HttpResponse(200, {
        models: [
          { slug: "third", visibility: "list", priority: 3n },
          { slug: "hidden", visibility: "hide", priority: 0n },
          { slug: "first", visibility: "list", priority: 1n },
          { slug: "unavailable", visibility: "none", priority: -1n },
          { slug: "first", visibility: "list", priority: 2n },
        ],
      }),
    );
    const credentials = new OAuthCredentials({
      accessToken: "access",
      refreshToken: "refresh",
      expiresAt: 9000,
      accountId: "acct",
      residency: "eu",
    });
    const models = await new OpenAIAuth({ request: http.request }).subscriptionModels(credentials);
    expect(models).toEqual(["first", "third"]);
    expect(Object.isFrozen(models)).toBe(true);
    expect(http.calls[0]!.slice(0, 2)).toEqual([
      "GET",
      "https://chatgpt.com/backend-api/codex/models?client_version=0.155.1",
    ]);
    expect(http.calls[0]![2].headers).toEqual({
      "User-Agent": USER_AGENT,
      Authorization: "Bearer access",
      "ChatGPT-Account-Id": "acct",
      originator: "yian",
      "x-openai-internal-codex-residency": "eu",
    });
    for (const clientVersion of ["", "1 2", null, 5]) {
      const error = await rejected(
        new OpenAIAuth({ request: new FakeHttp().request }).subscriptionModels(credentials, { clientVersion }),
      );
      expect(error).toBeInstanceOf(RangeError);
      expect(error.message).toBe("Invalid model catalog client version");
    }
  });

  const malformedCatalogs: [string, "api" | "subscription", unknown, string][] = [
    ["empty api list", "api", { data: [] }, "OpenAI returned an invalid or empty model list"],
    ["empty api id", "api", { data: [{ id: "" }] }, "OpenAI returned an invalid or empty model list"],
    ["empty models", "subscription", { models: [] }, "OpenAI returned no available subscription models"],
    [
      "only hidden models",
      "subscription",
      { models: [{ slug: "hidden", visibility: "hide", priority: 0n }] },
      "OpenAI returned no available subscription models",
    ],
    [
      "boolean priority",
      "subscription",
      { models: [{ slug: "bad", visibility: "list", priority: true }] },
      "OpenAI returned an invalid subscription model list",
    ],
    [
      "float priority",
      "subscription",
      { models: [{ slug: "bad", visibility: "list", priority: 1.5 }] },
      "OpenAI returned an invalid subscription model list",
    ],
    [
      "unknown visibility",
      "subscription",
      { models: [{ slug: "bad", visibility: "public", priority: 1n }] },
      "OpenAI returned an invalid subscription model list",
    ],
  ];
  for (const [label, kind, payload, message] of malformedCatalogs) {
    test(`a model catalog rejects malformed or empty lists: ${label}`, async () => {
      const auth = new OpenAIAuth({ request: new FakeHttp(new HttpResponse(200, payload)).request });
      const error = await rejected(
        kind === "api" ? auth.apiModels(new ApiKeyCredentials("key")) : auth.subscriptionModels(SUBSCRIPTION()),
      );
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe(message);
    });
  }

  const methods: Record<string, (auth: OpenAIAuth) => Promise<unknown>> = {
    api: (auth) => auth.apiModels(new ApiKeyCredentials("key")),
    subscription: (auth) => auth.subscriptionModels(SUBSCRIPTION()),
    refresh: (auth) => auth.refresh(SUBSCRIPTION()),
    device: (auth) => auth.deviceLogin(() => {}),
  };
  for (const [method, call] of Object.entries(methods)) {
    test(`HTTP failures do not echo secrets or fall back: ${method}`, async () => {
      const http = new FakeHttp(new HttpResponse(401, { error: "secret-do-not-print" }));
      const error = await rejected(call(new OpenAIAuth({ request: http.request })));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toMatch(/HTTP 401/);
      expect(error.message).not.toContain("secret");
      expect(http.calls).toHaveLength(1);
    });
  }

  test("an HTTP failure sets the status on AuthError", async () => {
    for (const status of [401, 403, 404]) {
      const http = new FakeHttp(new HttpResponse(status, { error: "secret-do-not-print" }));
      const error = await rejected(new OpenAIAuth({ request: http.request }).subscriptionModels(SUBSCRIPTION()));
      expect(error).toBeInstanceOf(AuthError);
      expect((error as AuthError).status).toBe(status);
    }
    const http = new FakeHttp(new HttpResponse(403, { error: "secret-do-not-print" }));
    const error = await rejected(new OpenAIAuth({ request: http.request }).refresh(SUBSCRIPTION()));
    expect(error).toBeInstanceOf(AuthError);
    expect((error as AuthError).status).toBe(403);
  });

  test("an AuthError without an HTTP status has a null status and no cause", () => {
    const error = new AuthError("x");
    expect(error.status).toBeNull();
    expect("cause" in error).toBe(false);
    const cause = new Error("inner");
    const wrapped = new AuthError("x", { cause });
    expect(wrapped.cause).toBe(cause);
    expect(wrapped.status).toBeNull();
    expect(new AuthError("x", { status: 401 }).status).toBe(401);
  });

  test("cancellation comes before the network", async () => {
    const controller = new AbortController();
    const reason = new Error("stopped by host");
    controller.abort(reason);
    const http = new FakeHttp();
    const auth = new OpenAIAuth({ request: http.request, signal: controller.signal });
    expect(await rejected(auth.deviceLogin(() => {}))).toBe(reason);
    expect(await rejected(auth.browserLogin(() => {}, { awaitCallback: (uri) => uri }))).toBe(reason);
    expect(await rejected(auth.refresh(SUBSCRIPTION()))).toBe(reason);
    expect(http.calls).toEqual([]);
  });

  for (const cancel of [false, true]) {
    test(`device polling has a bounded cancellable wait: ${cancel ? "cancel" : "timeout"}`, async () => {
      const scheduler = virtualScheduler(1_000_000);
      const http = new FakeHttp(
        new HttpResponse(200, { device_auth_id: "id", usercode: "code", interval: "5" }),
        new HttpResponse(404, {}),
      );
      const controller = new AbortController();
      const reason = new Error("stopped by host");
      if (cancel) void scheduler.sleep(500).then(() => controller.abort(reason));
      const auth = new OpenAIAuth({ request: http.request, scheduler, signal: controller.signal });
      const error = await rejected(auth.deviceLogin(() => {}, { timeoutMs: 1000 }));
      if (cancel) {
        expect(error).toBe(reason);
      } else {
        expect(error).toBeInstanceOf(AuthError);
        expect(error.message).toBe("OpenAI login timed out");
      }
      expect(http.calls).toHaveLength(2);
      expect(scheduler.now()).toBeLessThanOrEqual(1_001_000);
    });
  }

  const badIntervals: [string, unknown][] = [
    ['"nan"', "nan"],
    ['"inf"', "inf"],
    ['"infinity"', "infinity"],
    ["true", true],
    ['"1__0"', "1__0"],
    ['"_1"', "_1"],
    ['"1_"', "1_"],
    ['""', ""],
    ['"0x10"', "0x10"],
    ["[]", []],
    ['{"$float": "inf"}', { $float: "inf" }],
    ["null", null],
    ["10n ** 400n", 10n ** 400n],
  ];
  for (const [label, interval] of badIntervals) {
    test(`device login rejects a non-finite or non-numeric interval: ${label}`, async () => {
      const http = new FakeHttp(new HttpResponse(200, { device_auth_id: "id", user_code: "code", interval }));
      const display: string[] = [];
      const error = await rejected(
        new OpenAIAuth({ request: http.request }).deviceLogin((_url, code) => void display.push(code)),
      );
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe("OpenAI returned an invalid device polling interval");
      expect(http.calls).toHaveLength(1);
      expect(display).toEqual([]);
    });
  }

  for (const [interval, gapMs] of [
    ["0.5", 1000],
    ["1_0", 10_000],
    [" 2.5e0 ", 2500],
    [3n, 3000],
    [1.5, 1500],
  ] as const) {
    test(`device polling interval ${JSON.stringify(String(interval))} waits ${gapMs} ms`, async () => {
      const scheduler = virtualScheduler(1_000_000);
      const http = new FakeHttp(
        new HttpResponse(200, { device_auth_id: "id", user_code: "code", interval }),
        new HttpResponse(403, {}),
        new HttpResponse(200, { authorization_code: "c", code_verifier: "v" }),
        new HttpResponse(200, tokens()),
      );
      http.clock = scheduler;
      await new OpenAIAuth({ request: http.request, scheduler }).deviceLogin(() => {});
      expect(http.times[2]! - http.times[1]!).toBe(gapMs);
    });
  }

  test("a huge device interval doesn't overflow the sleep; the login times out", async () => {
    const scheduler = virtualScheduler(1_000_000);
    const http = new FakeHttp(
      new HttpResponse(200, { device_auth_id: "id", user_code: "code", interval: 1e306 }),
      new HttpResponse(404, {}),
    );
    const error = await rejected(
      new OpenAIAuth({ request: http.request, scheduler }).deviceLogin(() => {}, { timeoutMs: 5000 }),
    );
    expect(error).toBeInstanceOf(AuthError);
    expect(error.message).toBe("OpenAI login timed out");
    expect(scheduler.now()).toBe(1_005_000);
  });

  const invalidDeviceData: [string, Record<string, unknown>][] = [
    ["missing device_auth_id", { user_code: "code" }],
    ["user_code with a space", { device_auth_id: "id", user_code: "AB CD" }],
    ["user_code null beside usercode", { device_auth_id: "id", user_code: null, usercode: "X" }],
    ["number device_auth_id", { device_auth_id: 5n, user_code: "code" }],
  ];
  for (const [label, data] of invalidDeviceData) {
    test(`invalid device authorization data is refused: ${label}`, async () => {
      const http = new FakeHttp(new HttpResponse(200, data));
      const error = await rejected(new OpenAIAuth({ request: http.request }).deviceLogin(() => {}));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe("OpenAI returned invalid device authorization data");
      expect(http.calls).toHaveLength(1);
    });
  }

  test("usercode is accepted when user_code is absent", async () => {
    const http = new FakeHttp(
      new HttpResponse(200, { device_auth_id: "id", usercode: "X-Y" }),
      new HttpResponse(200, { authorization_code: "c", code_verifier: "v" }),
      new HttpResponse(200, tokens()),
    );
    const display: string[] = [];
    await new OpenAIAuth({ request: http.request }).deviceLogin((_url, code) => void display.push(code));
    expect(display).toEqual(["X-Y"]);
    expect(http.calls[1]![2].jsonBody).toEqual({ device_auth_id: "id", user_code: "X-Y" });
  });

  test("a failed poll and a missing authorization code are refused", async () => {
    const failed = new FakeHttp(
      new HttpResponse(200, { device_auth_id: "id", user_code: "code" }),
      new HttpResponse(500, { error: "boom" }),
    );
    const error = await rejected(new OpenAIAuth({ request: failed.request }).deviceLogin(() => {}));
    expect(error.message).toBe("OpenAI authentication request failed (HTTP 500)");
    expect((error as AuthError).status).toBe(500);
    const missing = new FakeHttp(
      new HttpResponse(200, { device_auth_id: "id", user_code: "code" }),
      new HttpResponse(200, { code_verifier: "v" }),
    );
    const missingError = await rejected(new OpenAIAuth({ request: missing.request }).deviceLogin(() => {}));
    expect(missingError).toBeInstanceOf(AuthError);
    expect(missingError.message).toBe("OpenAI returned invalid authorization data");
    expect((missingError as AuthError).status).toBeNull();
    expect(missing.calls).toHaveLength(2);
  });

  test("the request timeout and the login timeout are checked", async () => {
    for (const requestTimeoutMs of [0, -1, NaN, Infinity]) {
      const error = thrown(() => new OpenAIAuth({ requestTimeoutMs }));
      expect(error).toBeInstanceOf(RangeError);
      expect(error.message).toBe("Invalid authentication request timeout");
    }
    const http = new FakeHttp();
    const auth = new OpenAIAuth({ request: http.request, requestTimeoutMs: 1 });
    for (const timeoutMs of [0, NaN, Infinity]) {
      for (const login of [
        () => auth.deviceLogin(() => {}, { timeoutMs }),
        () => auth.browserLogin(() => {}, { awaitCallback: (uri) => uri, timeoutMs }),
      ]) {
        const error = await rejected(login());
        expect(error).toBeInstanceOf(RangeError);
        expect(error.message).toBe("Invalid authentication timeout");
      }
    }
    expect(http.calls).toEqual([]);
  });

  class SubResponse extends HttpResponse {}
  const invalidResponses: [string, unknown, string][] = [
    ["a plain object", { status: 200, data: { data: [{ id: "m" }] } }, "returned an invalid response"],
    ["a subclass", new SubResponse(200, { data: [{ id: "m" }] }), "returned an invalid response"],
    ["undefined", undefined, "returned an invalid response"],
    ["status 99", new HttpResponse(99, {}), "returned an invalid response"],
    ["status 600", new HttpResponse(600, {}), "returned an invalid response"],
    ["status 1.5", new HttpResponse(1.5, {}), "returned an invalid response"],
    ["an array body", new HttpResponse(200, [{ id: "m" }]), "returned malformed data"],
    ["a null body", new HttpResponse(200, null), "returned malformed data"],
  ];
  for (const [label, response, message] of invalidResponses) {
    test(`a response that isn't an HttpResponse with a valid status is refused: ${label}`, async () => {
      const auth = new OpenAIAuth({ request: async () => response as HttpResponse });
      const error = await rejected(auth.apiModels(new ApiKeyCredentials("key")));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe(`OpenAI authentication ${message}`);
    });
  }

  test("the deadline aborts an in-flight request", async () => {
    const scheduler = virtualScheduler(1_000_000);
    const signals: (AbortSignal | undefined)[] = [];
    const auth = new OpenAIAuth({
      request: (_method, _url, options) => {
        signals.push(options.signal);
        return never();
      },
      scheduler,
    });
    const urls: string[] = [];
    const error = await rejected(
      auth.browserLogin((url) => void urls.push(url), { awaitCallback: callbackWith(urls, "code=c"), timeoutMs: 1000 }),
    );
    expect(error).toBeInstanceOf(AuthError);
    expect(error.message).toBe("OpenAI browser login timed out");
    expect(signals).toHaveLength(1);
    expect(signals[0]!.aborted).toBe(true);
    expect(signals[0]!.reason).toBe(error);
    expect(scheduler.now()).toBe(1_001_000);
  });

  test("host callbacks are bounded by the deadline", async () => {
    const scheduler = virtualScheduler(1_000_000);
    const http = new FakeHttp(new HttpResponse(200, { device_auth_id: "id", user_code: "code" }));
    const auth = new OpenAIAuth({ request: http.request, scheduler });
    for (const login of [
      () => auth.browserLogin(() => {}, { awaitCallback: never, timeoutMs: 1000 }),
      () => auth.browserLogin(never, { awaitCallback: (uri) => uri, timeoutMs: 1000 }),
    ]) {
      const error = await rejected(login());
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe("OpenAI browser login timed out");
    }
    const error = await rejected(auth.deviceLogin(never, { timeoutMs: 1000 }));
    expect(error).toBeInstanceOf(AuthError);
    expect(error.message).toBe("OpenAI login timed out");
    expect(http.calls).toHaveLength(1);
  });

  test("a stop while openUrl hangs rejects with the reason", async () => {
    const scheduler = virtualScheduler(1_000_000);
    const controller = new AbortController();
    const reason = new Error("stopped by host");
    void scheduler.sleep(100).then(() => controller.abort(reason));
    const auth = new OpenAIAuth({ request: new FakeHttp().request, scheduler, signal: controller.signal });
    const error = await rejected(auth.browserLogin(never, { awaitCallback: (uri) => uri }));
    expect(error).toBe(reason);
    expect(scheduler.now()).toBe(1_000_100);
  });

  for (const phase of ["headers", "body", "idle_headers", "idle_body"] as const) {
    for (const cancel of [false, true]) {
      const label = `${phase}, ${cancel ? "cancel" : "timeout"}`;
      test(`http trickle respects the deadline, cancellation, and closes the socket: ${label}`, async () => {
        const controller = new AbortController();
        const reason = new Error("stopped by host");
        let peerClosed!: () => void;
        const closed = new Promise<void>((resolve) => (peerClosed = resolve));
        const serverErrors: unknown[] = [];
        const timers: ReturnType<typeof setInterval>[] = [];
        const sockets: net.Socket[] = [];
        const wait = new AbortController();
        const server = net.createServer((socket) => {
          sockets.push(socket);
          socket.on("error", () => {});
          socket.on("close", () => peerClosed());
          let received = "";
          socket.on("data", (chunk) => {
            if (received.includes("\r\n\r\n")) return;
            received += chunk.toString("latin1");
            if (!received.includes("\r\n\r\n")) return;
            const head = phase.endsWith("headers")
              ? "HTTP/1.1 200 OK\r\nX-Slow: "
              : "HTTP/1.1 200 OK\r\nContent-Length: 4096\r\n\r\n";
            socket.write(head, () => {
              if (cancel) controller.abort(reason);
            });
            if (phase.startsWith("idle")) return;
            let sent = 0;
            const timer = setInterval(() => {
              if (sent++ >= 20 || socket.destroyed) return clearInterval(timer);
              socket.write(" ");
            }, 50);
            timers.push(timer);
          });
        });
        server.on("error", (error) => serverErrors.push(error));
        await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
        const { port } = server.address() as AddressInfo;
        try {
          const auth = new OpenAIAuth({
            request: (method, _url, options) => request(method, `http://127.0.0.1:${port}/`, options),
            requestTimeoutMs: 250,
            signal: controller.signal,
            scheduler: realScheduler,
          });
          const start = performance.now();
          const error = await rejected(auth.apiModels(new ApiKeyCredentials("test-only-key")));
          if (cancel) {
            expect(error).toBe(reason);
          } else {
            expect(error).toBeInstanceOf(AuthError);
            expect(error.message).toBe("OpenAI authentication request failed (timed out)");
          }
          expect(performance.now() - start).toBeLessThan(700);
          const peer = await Promise.race([
            closed.then(() => true),
            realScheduler.sleep(1000, wait.signal).then(
              () => false,
              () => false,
            ),
          ]);
          expect(peer).toBe(true);
        } finally {
          wait.abort();
          for (const timer of timers) clearInterval(timer);
          // A socket still open would hold server.close until the runner's timeout.
          for (const socket of sockets) socket.destroy();
          await new Promise((resolve) => server.close(resolve));
        }
        expect(serverErrors).toEqual([]);
      });
    }
  }
});

/** Send `data` to the login callback listener and return everything it answers before closing. */
function callbackExchange(data: string | Buffer, options: { end?: boolean } = {}): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const socket = net.connect({ host: "127.0.0.1", port: 1455 }, () => {
      if (options.end) socket.end(data);
      else socket.write(data);
    });
    const chunks: Buffer[] = [];
    socket.on("data", (chunk) => chunks.push(chunk));
    socket.on("error", reject);
    socket.on("close", () => resolve(Buffer.concat(chunks)));
  });
}

/** Open a connection to the login callback listener that sends nothing. */
function idleConnection(): net.Socket {
  const socket = net.connect({ host: "127.0.0.1", port: 1455 });
  socket.on("error", () => {});
  return socket;
}

/** A valid callback request carrying the state of the authorize `url`. */
function callbackRequest(url: string, version = "HTTP/1.1"): string {
  const state = new URL(url).searchParams.get("state");
  return `GET /auth/callback?code=code&state=${state} ${version}\r\nHost: localhost:1455\r\n\r\n`;
}

/** The listener's exact answer for `status` and `body`. */
function callbackAnswer(status: string, body: string): string {
  return (
    `HTTP/1.1 ${status}\r\nContent-Type: text/plain; charset=utf-8\r\n` +
    `Content-Length: ${Buffer.byteLength(body)}\r\nConnection: close\r\n\r\n${body}`
  );
}

/** Bind 127.0.0.1:1455 and release it, proving no listener still holds it. */
async function expectCallbackPortFree(): Promise<void> {
  const server = net.createServer();
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen({ host: "127.0.0.1", port: 1455 }, resolve);
  });
  await new Promise((resolve) => server.close(resolve));
}

describe("browser callback listener", () => {
  test("the listener is closed after success", async () => {
    const http = new FakeHttp(new HttpResponse(200, tokens()));
    const replies: Promise<Buffer>[] = [];
    const auth = new OpenAIAuth({ request: http.request, scheduler: realScheduler });
    const credentials = await auth.browserLogin((url) => void replies.push(callbackExchange(callbackRequest(url))), {
      timeoutMs: 3000,
    });
    const reply = (await replies[0]!).toString("latin1");
    expect(reply).toStartWith("HTTP/1.1 200 OK");
    expect(reply).toEndWith("Authorization received. Return to Yian.");
    expect(credentials.accountId).toBe("account-test");
    expect(http.calls[0]![2].form!.code).toBe("code");
    await expectCallbackPortFree();
  });

  test("the listener is closed when the user cancels", async () => {
    const unhandled: unknown[] = [];
    const guard = (reason: unknown) => void unhandled.push(reason);
    process.on("unhandledRejection", guard);
    try {
      const cancelled = new Error("cancelled by user");
      const auth = new OpenAIAuth({ request: new FakeHttp().request, scheduler: realScheduler });
      const error = await rejected(
        auth.browserLogin(() => {
          throw cancelled;
        }),
      );
      expect(error).toBe(cancelled);
      await realScheduler.sleep(50);
    } finally {
      process.off("unhandledRejection", guard);
    }
    expect(unhandled).toEqual([]);
    await expectCallbackPortFree();
  });

  test("the callback deadline survives an idle local connection", async () => {
    const sockets: net.Socket[] = [];
    const auth = new OpenAIAuth({ request: new FakeHttp().request, scheduler: realScheduler });
    const start = performance.now();
    try {
      const error = await rejected(auth.browserLogin(() => void sockets.push(idleConnection()), { timeoutMs: 300 }));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toMatch(/timed out/);
      expect(performance.now() - start).toBeLessThan(800);
    } finally {
      for (const socket of sockets) socket.destroy();
    }
    await expectCallbackPortFree();
  });

  test("an idle connection opened first doesn't hold up a real callback", async () => {
    const http = new FakeHttp(new HttpResponse(200, tokens()));
    const sockets: net.Socket[] = [];
    const replies: Promise<Buffer>[] = [];
    const auth = new OpenAIAuth({ request: http.request, scheduler: realScheduler });
    const start = performance.now();
    try {
      const credentials = await auth.browserLogin(
        (url) => {
          sockets.push(idleConnection());
          replies.push(callbackExchange(callbackRequest(url)));
        },
        { timeoutMs: 3000 },
      );
      expect(credentials.accountId).toBe("account-test");
      expect(performance.now() - start).toBeLessThan(1000);
      expect((await replies[0]!).toString("latin1")).toStartWith("HTTP/1.1 200 OK");
    } finally {
      for (const socket of sockets) socket.destroy();
    }
    await expectCallbackPortFree();
  });

  for (const cancel of [false, true]) {
    const label = cancel ? "cancel" : "timeout";
    test(`the callback checks the deadline and cancellation during slow headers: ${label}`, async () => {
      const controller = new AbortController();
      const reason = new Error("stopped by host");
      const sockets: net.Socket[] = [];
      const timers: ReturnType<typeof setInterval>[] = [];
      const trickle = () => {
        const socket = idleConnection();
        sockets.push(socket);
        let sent = 0;
        const timer = setInterval(() => {
          if (sent++ >= 20 || socket.destroyed) return clearInterval(timer);
          socket.write("G", () => {
            if (cancel) controller.abort(reason);
          });
        }, 50);
        timers.push(timer);
      };
      const auth = new OpenAIAuth({
        request: new FakeHttp().request,
        scheduler: realScheduler,
        signal: controller.signal,
      });
      const start = performance.now();
      try {
        const error = await rejected(auth.browserLogin(trickle, { timeoutMs: 250 }));
        if (cancel) expect(error).toBe(reason);
        else expect(error).toBeInstanceOf(AuthError);
        expect(performance.now() - start).toBeLessThan(700);
      } finally {
        for (const timer of timers) clearInterval(timer);
        for (const socket of sockets) socket.destroy();
      }
      await expectCallbackPortFree();
    });
  }

  test("invalid requests get 400 or 404 and a valid HTTP/1.0 callback still succeeds", async () => {
    const http = new FakeHttp(new HttpResponse(200, tokens()));
    const bad = callbackAnswer("400 Bad Request", "Invalid callback request.");
    const unknown = callbackAnswer("404 Not Found", "Unknown callback path.");
    const replies: [string, string][] = [];
    const auth = new OpenAIAuth({ request: http.request, scheduler: realScheduler });
    const credentials = await auth.browserLogin(
      async (url) => {
        const cases: [string | Buffer, string, boolean?][] = [
          ["POST /auth/callback HTTP/1.1\r\nHost: localhost:1455\r\n\r\n", bad],
          ["GET /other HTTP/1.1\r\n\r\n", unknown],
          ["GET //evil/auth/callback HTTP/1.1\r\n\r\n", unknown],
          ["GET /auth/callback HTTP/2.0\r\n\r\n", bad],
          ["GET /auth/callback HTTP/1.1 extra\r\n\r\n", bad],
          [Buffer.from("GET /auth/callback?x=\xe9 HTTP/1.1\r\n\r\n", "latin1"), bad],
          ["GET /auth/callback HTTP/1.1\r\nHost: localhost:1455\r\n", bad, true],
          [callbackRequest(url, "HTTP/1.0"), callbackAnswer("200 OK", "Authorization received. Return to Yian.")],
        ];
        for (const [data, expected, end] of cases) {
          replies.push([(await callbackExchange(data, { end })).toString("latin1"), expected]);
        }
      },
      { timeoutMs: 3000 },
    );
    for (const [reply, expected] of replies) expect(reply).toBe(expected);
    expect(replies).toHaveLength(8);
    expect(credentials.accountId).toBe("account-test");
    expect(http.calls).toHaveLength(1);
    await expectCallbackPortFree();
  });

  test("a callback with the wrong or no state gets 400 and the login waits for the real one", async () => {
    const http = new FakeHttp(new HttpResponse(200, tokens()));
    const mismatch = callbackAnswer("400 Bad Request", "Callback state did not match this login.");
    const replies: [string, string][] = [];
    const auth = new OpenAIAuth({ request: http.request, scheduler: realScheduler });
    const credentials = await auth.browserLogin(
      async (url) => {
        const state = new URL(url).searchParams.get("state");
        const cases: [string, string][] = [
          ["GET /auth/callback?code=old&state=stale HTTP/1.1\r\n\r\n", mismatch],
          ["GET /auth/callback?code=old HTTP/1.1\r\n\r\n", mismatch],
          [`GET /auth/callback?code=old&state=${state}&state=${state} HTTP/1.1\r\n\r\n`, mismatch],
          [callbackRequest(url), callbackAnswer("200 OK", "Authorization received. Return to Yian.")],
        ];
        for (const [data, expected] of cases) {
          replies.push([(await callbackExchange(data)).toString("latin1"), expected]);
        }
      },
      { timeoutMs: 3000 },
    );
    for (const [reply, expected] of replies) expect(reply).toBe(expected);
    expect(replies).toHaveLength(4);
    expect(credentials.accountId).toBe("account-test");
    expect(http.calls).toHaveLength(1);
    expect(http.calls[0]![2].form!.code).toBe("code");
    await expectCallbackPortFree();
  });

  test("a taken port is refused before the browser opens", async () => {
    const blocker = net.createServer();
    await new Promise<void>((resolve, reject) => {
      blocker.once("error", reject);
      blocker.listen({ host: "127.0.0.1", port: 1455 }, resolve);
    });
    const opened: string[] = [];
    try {
      const auth = new OpenAIAuth({ request: new FakeHttp().request, scheduler: realScheduler });
      const error = await rejected(auth.browserLogin((url) => void opened.push(url), { timeoutMs: 1000 }));
      expect(error).toBeInstanceOf(AuthError);
      expect(error.message).toBe("Could not open the local login callback; use device login");
      expect(error.cause).toBeUndefined();
      expect(opened).toEqual([]);
    } finally {
      await new Promise((resolve) => blocker.close(resolve));
    }
    await expectCallbackPortFree();
  });
});

const BUILT = join(import.meta.dirname, "..", "..", "dist", "tests", "llm_clients", "auth_both_runtimes.js");

const NODE = testNode(BUILT);

describe("the both-runtime scenarios", () => {
  // More than the cross-process scenario's own 20 s limit, so that limit reports first.
  for (const [name, run] of Object.entries(SCENARIOS)) test(name, run, 30_000);

  test.skipIf(!NODE)(
    "all pass on Node, built",
    () => {
      const result = spawnSync(NODE!, [BUILT], { encoding: "utf8", timeout: 60_000 });
      const context = `signal: ${result.signal}\nstderr: ${result.stderr}\nstdout: ${result.stdout}`;
      expect(result.stdout.trim(), context).not.toBe("");
      const lines = result.stdout.trim().split("\n").map((line) => {
        let parsed: { name?: unknown; ok?: unknown; error?: string };
        try {
          parsed = JSON.parse(line);
        } catch {
          throw new Error(`not a JSON line: ${line}\n${context}`);
        }
        return parsed;
      });
      expect(lines.map((line) => line.name)).toEqual(Object.keys(SCENARIOS));
      for (const line of lines) expect(line, line.error).toEqual({ name: line.name, ok: true });
      expect(result.status, context).toBe(0);
    },
    90_000,
  );
});
