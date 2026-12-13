/**
 * Authentication scenarios written once for both runtimes: the connection store across processes,
 * the browser callback listener, `http.ts`'s `request`, and the device flow over HTTP. They are
 * plain async functions using `node:assert/strict`, so the same checks run as Bun tests
 * (`provider_auth.test.ts`) and, built, on Node, where this module is the main one and prints one
 * JSON line per scenario. Run with `child` as its first argument, it is one of the processes a
 * scenario spawns.
 */

import assert from "node:assert/strict";
import { type ChildProcess, spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import net, { type AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

import { ProviderError } from "../../src/llm/errors.ts";
import {
  ApiKeyCredentials,
  AuthError,
  HttpResponse,
  OAuthCredentials,
  type SavedConnection,
} from "../../src/llm_clients/auth/common.ts";
import { request } from "../../src/llm_clients/auth/http.ts";
import { type AuthRequest, OpenAIAuth } from "../../src/llm_clients/auth/openai.ts";
import { ConnectionStore } from "../../src/llm_clients/auth/store.ts";
import { realScheduler, USER_AGENT } from "../../src/platform.ts";

/** A spawned child, with everything it printed so far and its exit. */
interface Child {
  process: ChildProcess;
  stdout: () => string;
  stderr: () => string;
  exited: Promise<number | null>;
}

/** Spawn this module as a child doing `job`; its argv holds no secret. */
function spawnChild(job: ConnectionJob): Child {
  const child = spawn(process.execPath, [fileURLToPath(import.meta.url), "child", JSON.stringify(job)], {
    stdio: "pipe",
  });
  let stdout = "";
  let stderr = "";
  child.stdout.setEncoding("utf8").on("data", (chunk: string) => {
    stdout += chunk;
  });
  child.stderr.setEncoding("utf8").on("data", (chunk: string) => {
    stderr += chunk;
  });
  // A child that dies after `ready` makes the `go` write fail with EPIPE; its exit code and
  // stderr already report why.
  child.stdin.on("error", () => {});
  const exited = new Promise<number | null>((resolve, reject) => {
    child.on("error", reject);
    child.on("close", (code) => resolve(code));
  });
  return { process: child, stdout: () => stdout, stderr: () => stderr, exited };
}

/** Resolve once `child` has printed `ready`; reject if it exits first. */
function ready(child: Child): Promise<void> {
  return new Promise((resolve, reject) => {
    const check = () => {
      if (child.stdout().split("\n").includes("ready")) resolve();
    };
    child.process.stdout!.on("data", check);
    check();
    child.exited.then(
      () => reject(new Error(`a child exited before it was ready; stderr:\n${child.stderr()}`)),
      reject,
    );
  });
}

/** Print `ready`, then wait for `go` on stdin. */
async function awaitGo(): Promise<void> {
  console.log("ready");
  let input = "";
  for await (const chunk of process.stdin) {
    input += String(chunk);
    if (input.includes("go\n")) break;
  }
}

/**
 * What a connection child does: refresh `id`, or add `names`. `hang` refreshes, then holds its locks
 * until killed: before writing the new tokens, and at `rename` or `renamed`, before or after the
 * written file takes the store's place.
 */
interface ConnectionJob {
  mode: "refresh" | "hang" | "add";
  at?: "refreshed" | "rename" | "renamed";
  path: string;
  id?: string;
  name?: string;
  origin?: string;
  names?: string[];
}

/** Return an `AuthRequest` sending every OpenAI URL to `origin` instead. */
function toServer(origin: string): AuthRequest {
  return (method, url, options) => {
    const target = new URL(url);
    return request(method, origin + target.pathname + target.search, options);
  };
}

/** The connection child: print `ready`, wait for `go`, do `job`, print what it got. */
async function connectionChild(job: ConnectionJob): Promise<void> {
  await awaitGo();
  const store = new ConnectionStore(job.path);
  if (job.mode === "add") {
    for (const name of job.names!) {
      await store.add(name, { provider: "anthropic", credentials: new ApiKeyCredentials(`sk-${name}`), model: "m" });
    }
    console.log("added");
    return;
  }
  const auth = new OpenAIAuth({ request: toServer(job.origin!), scheduler: realScheduler });
  const { mode, at = "refreshed" } = job;
  if (mode === "hang" && at !== "refreshed") {
    // The store's write is synchronous, so only a blocked thread stops inside it.
    const rename = fs.renameSync;
    fs.renameSync = (from, to) => {
      if (at === "renamed") rename(from, to);
      fs.writeSync(1, "refreshed\n");
      Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 60_000);
    };
  }
  const { credentials } = await store.credentials(job.id!, {
    name: job.name!,
    refresh: async (current) => {
      const fresh = await auth.refresh(current);
      if (mode === "hang" && at === "refreshed") {
        console.log("refreshed");
        // Holds the refresh lock, never writing back, until the parent kills this process.
        await realScheduler.sleep(60_000);
      }
      return fresh;
    },
  });
  console.log((credentials as OAuthCredentials).accessToken);
}

/**
 * Run `body` with a fresh folder, a list of the children it spawns, and a 20 s limit to race them
 * against; however it ends, kill and reap every child, then remove the folder.
 */
async function withChildren(
  body: (tmp: string, children: Child[], limit: Promise<never>) => Promise<void>,
): Promise<void> {
  const children: Child[] = [];
  let timer: ReturnType<typeof setTimeout> | undefined;
  const tmp = fs.mkdtempSync(join(tmpdir(), "yian-auth-"));
  try {
    const limit = new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error("the children didn't finish within 20 s")), 20_000);
    });
    limit.catch(() => {});
    await body(tmp, children, limit);
  } finally {
    clearTimeout(timer);
    for (const child of children) child.process.kill("SIGKILL");
    await Promise.allSettled(children.map((child) => child.exited));
    fs.rmSync(tmp, { recursive: true, force: true });
  }
}

/** Start `children` together and wait, within `limit`, until each exits 0. */
async function finish(children: Child[], limit: Promise<never>): Promise<void> {
  await Promise.race([Promise.all(children.map(ready)), limit]);
  for (const child of children) child.process.stdin!.end("go\n");
  const codes = await Promise.race([Promise.all(children.map((child) => child.exited)), limit]);
  for (const [i, child] of children.entries()) assert.equal(codes[i], 0, `a child failed; stderr:\n${child.stderr()}`);
}

/** Save an expired subscription connection `name` whose refresh token is `refreshToken`. */
async function expired(path: string, name: string, refreshToken: string): Promise<SavedConnection> {
  const credentials = new OAuthCredentials({ accessToken: "old", refreshToken, expiresAt: 900, accountId: "acct" });
  return (await new ConnectionStore(path).add(name, { provider: "openai", credentials, model: "m" })).connection;
}

/** The refresh token a token request sent. */
function grant(received: Received): string | null {
  return new URLSearchParams(received.body).get("refresh_token");
}

/** The access token the fake token endpoint gives for `refreshToken`. */
function accessFor(refreshToken: string): string {
  return `${jwt("acct")}-${refreshToken}`;
}

/** Answer `res` with `status` and `body` as JSON. */
function reply(res: http.ServerResponse, status: number, body: unknown): void {
  res.writeHead(status, { "content-type": "application/json" });
  res.end(JSON.stringify(body));
}

/** Answer a refresh with new tokens: `accessFor` its refresh token, and that token rotated to `<token>-next`. */
function rotate(res: http.ServerResponse, received: Received): void {
  const token = grant(received)!;
  reply(res, 200, { access_token: accessFor(token), refresh_token: `${token}-next`, expires_in: 3600 });
}

/** Three processes refresh one expired connection at once: the token endpoint is called once, and all get its tokens. */
async function connectionRefreshIsSharedAcrossProcesses(): Promise<void> {
  const server = await localServer((res, received) => void setTimeout(() => rotate(res, received), 200));
  try {
    await withChildren(async (tmp, children, limit) => {
      const path = join(tmp, "auth", "auth.json");
      const { id } = await expired(path, "me", "r");
      const job: ConnectionJob = { mode: "refresh", path, id, name: "me", origin: server.origin };
      for (let i = 0; i < 3; i++) children.push(spawnChild(job));
      await finish(children, limit);
      for (const child of children) assert.deepEqual(child.stdout().trim().split("\n"), ["ready", accessFor("r")]);
      assert.deepEqual(server.received.map(grant), ["r"]);
      const stored = (await new ConnectionStore(path).credentials(id, { name: "me" })).credentials as OAuthCredentials;
      assert.equal(stored.refreshToken, "r-next");
    });
  } finally {
    await server.close();
  }
}

/** Two processes refresh two connections: the token endpoint answers only once both have called it. */
async function connectionsRefreshInParallelAcrossProcesses(): Promise<void> {
  const held: (() => void)[] = [];
  const server = await localServer((res, received) => {
    held.push(() => rotate(res, received));
    if (held.length === 2) for (const answer of held) answer();
  });
  try {
    await withChildren(async (tmp, children, limit) => {
      const path = join(tmp, "auth", "auth.json");
      for (const name of ["a", "b"]) {
        const { id } = await expired(path, name, `${name}-r`);
        children.push(spawnChild({ mode: "refresh", path, id, name, origin: server.origin }));
      }
      await finish(children, limit);
      assert.deepEqual(children.map((child) => child.stdout().trim().split("\n")), [
        ["ready", accessFor("a-r")],
        ["ready", accessFor("b-r")],
      ]);
      assert.deepEqual(server.received.map(grant).sort(), ["a-r", "b-r"]);
    });
  } finally {
    await server.close();
  }
}

/**
 * A process killed after its refresh call, before writing the tokens back, frees the refresh lock;
 * the next call refreshes once with the stored token, which the server already rotated, and says
 * to sign in again.
 */
async function refreshKilledBeforeWriteBackIsBounded(): Promise<void> {
  const used = new Set<string>();
  const server = await localServer((res, received) => {
    const token = grant(received)!;
    if (used.has(token)) return reply(res, 400, { error: { code: "refresh_token_reused" } });
    used.add(token);
    rotate(res, received);
  });
  try {
    await withChildren(async (tmp, children, limit) => {
      const path = join(tmp, "auth", "auth.json");
      const { id } = await expired(path, "me", "r");
      const child = spawnChild({ mode: "hang", path, id, name: "me", origin: server.origin });
      children.push(child);
      await hung(child, limit);
      child.process.kill("SIGKILL");
      await child.exited;

      const auth = new OpenAIAuth({ request: toServer(server.origin), scheduler: realScheduler });
      const next = new ConnectionStore(path).credentials(id, { name: "me", refresh: (current) => auth.refresh(current) });
      const error = await Promise.race([next.then(() => null, (reason: unknown) => reason), limit]);
      assert.ok(error instanceof AuthError, String(error));
      assert.match(error.message, /refresh_token_reused\); sign in again$/);
      assert.deepEqual(server.received.map(grant), ["r", "r"]);
      const stored = new ConnectionStore(path).read().connections;
      assert.deepEqual(stored.map((connection) => connection.id), [id]);
    });
  } finally {
    await server.close();
  }
}

/** Start the `hang` child and wait, within `limit`, until it holds its locks. */
async function hung(child: Child, limit: Promise<never>): Promise<void> {
  await Promise.race([ready(child), limit]);
  child.process.stdin!.end("go\n");
  const refreshed = new Promise<void>((resolve) => {
    const check = () => child.stdout().includes("refreshed\n") && resolve();
    child.process.stdout!.on("data", check);
    check();
  });
  await Promise.race([refreshed, limit]);
}

/**
 * `addFrom` waits while a process refreshes its source. Once that process is killed, before, during or
 * after its write, it goes on at once and copies the old login or the new one, whole. The server
 * rotated the token already, so the old one's next refresh says to sign in again.
 */
async function addFromAfterItsSourceRefreshIsKilled(): Promise<void> {
  const used = new Set<string>();
  const server = await localServer((res, received) => {
    const token = grant(received)!;
    if (used.has(token)) return reply(res, 400, { error: { code: "refresh_token_reused" } });
    used.add(token);
    rotate(res, received);
  });
  try {
    await withChildren(async (tmp, children, limit) => {
      for (const at of ["refreshed", "rename", "renamed"] as const) {
        const path = join(tmp, at, "auth.json");
        const { id } = await expired(path, "me", at);
        const child = spawnChild({ mode: "hang", at, path, id, name: "me", origin: server.origin });
        children.push(child);
        await hung(child, limit);
        const real = new ConnectionStore(join(tmp, `${at}-real`, "auth.json"));
        let settled = false;
        const added = real.addFrom(new ConnectionStore(path), "me").finally(() => {
          settled = true;
        });
        await realScheduler.sleep(300);
        assert.deepEqual([settled, fs.existsSync(real.path)], [false, false]);
        child.process.kill("SIGKILL");
        await child.exited;
        const freed = performance.now();
        const { connection } = await Promise.race([added, limit]);
        // Far below the 30 s a wait for a held lock lasts.
        assert.ok(performance.now() - freed < 5_000);

        const read = (file: string) => JSON.parse(fs.readFileSync(file, "utf8")).connections.me.credentials;
        const saved = read(real.path);
        assert.deepEqual(saved, read(path));
        const tokens = at === "renamed" ? [accessFor(at), `${at}-next`] : ["old", at];
        assert.deepEqual([saved.access_token, saved.refresh_token], tokens);

        const auth = new OpenAIAuth({ request: toServer(server.origin), scheduler: realScheduler });
        const next = real.credentials(connection.id, { name: "me", refresh: (current) => auth.refresh(current) });
        if (at === "renamed") {
          await Promise.race([next, limit]);
        } else {
          await Promise.race([assert.rejects(next, /refresh_token_reused\); sign in again$/), limit]);
        }
      }
    });
  } finally {
    await server.close();
  }
}

/** Processes adding connections while others refresh lose no connection, and each refresh is written once. */
async function addsAndRefreshesAcrossProcessesLoseNothing(): Promise<void> {
  const server = await localServer((res, received) => void setTimeout(() => rotate(res, received), 100));
  try {
    await withChildren(async (tmp, children, limit) => {
      const path = join(tmp, "auth", "auth.json");
      const ids = new Map<string, string>();
      for (const name of ["a", "b"]) ids.set(name, (await expired(path, name, `${name}-r`)).id);
      const added = [0, 1, 2].map((i) => [0, 1, 2, 3].map((j) => `added-${i}-${j}`));
      for (const names of added) children.push(spawnChild({ mode: "add", path, names }));
      for (const [name, id] of ids) {
        const job: ConnectionJob = { mode: "refresh", path, id, name, origin: server.origin };
        for (let i = 0; i < 2; i++) children.push(spawnChild(job));
      }
      await finish(children, limit);
      assert.deepEqual(server.received.map(grant).sort(), ["a-r", "b-r"]);
      const store = new ConnectionStore(path);
      assert.deepEqual(
        store.read().connections.map((connection) => connection.name).sort(),
        ["a", "b", ...added.flat()].sort(),
      );
      for (const [name, id] of ids) {
        const stored = (await store.credentials(id, { name })).credentials as OAuthCredentials;
        assert.deepEqual([stored.accessToken, stored.refreshToken], [accessFor(`${name}-r`), `${name}-r-next`]);
      }
    });
  } finally {
    await server.close();
  }
}

/** Send `data` to the login callback listener and return everything it answers before closing. */
function callbackExchange(data: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const socket = net.connect({ host: "127.0.0.1", port: 1455 }, () => socket.write(data));
    const chunks: Buffer[] = [];
    socket.on("data", (chunk: Buffer) => chunks.push(chunk));
    socket.on("error", reject);
    socket.on("close", () => resolve(Buffer.concat(chunks).toString("latin1")));
  });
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

/** An unsigned JWT whose payload names `account` in OpenAI's auth claim. */
function jwt(account: string): string {
  const claims = { "https://api.openai.com/auth": { chatgpt_account_id: account } };
  return `header.${Buffer.from(JSON.stringify(claims)).toString("base64url")}.signature`;
}

/** A request a local server received. */
interface Received {
  method: string;
  path: string;
  headers: http.IncomingHttpHeaders;
  body: string;
}

/** A local HTTP server on 127.0.0.1. */
interface LocalServer {
  origin: string;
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
      const each = { method: req.method!, path: req.url!, headers: req.headers, body };
      received.push(each);
      handle(res, each);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  return {
    origin: `http://127.0.0.1:${port}`,
    received,
    async close() {
      server.closeAllConnections();
      await new Promise((resolve) => server.close(resolve));
    },
  };
}

/** A browser login whose callback arrives over TCP returns credentials and frees the port. */
async function browserLoginThroughTheListener(): Promise<void> {
  const forms: Readonly<Record<string, string>>[] = [];
  const exchange: AuthRequest = async (_method, _url, options) => {
    forms.push(options.form!);
    const tokens = { access_token: jwt("account-test"), refresh_token: "refresh-secret", expires_in: 3600n };
    return new HttpResponse(200, tokens);
  };
  const replies: Promise<string>[] = [];
  const auth = new OpenAIAuth({ request: exchange, scheduler: realScheduler });
  const credentials = await auth.browserLogin(
    (url) => {
      const state = new URL(url).searchParams.get("state");
      const callback = `GET /auth/callback?code=code&state=${state} HTTP/1.1\r\nHost: localhost:1455\r\n\r\n`;
      const reply = callbackExchange(callback);
      // Awaited below only when the login succeeds; a failed one must not leave it unhandled.
      reply.catch(() => {});
      replies.push(reply);
    },
    { timeoutMs: 5000 },
  );
  assert.equal(await replies[0], callbackAnswer("200 OK", "Authorization received. Return to Yian."));
  assert.equal(credentials.accountId, "account-test");
  assert.equal(credentials.refreshToken, "refresh-secret");
  assert.equal(forms.length, 1);
  assert.equal(forms[0]!.code, "code");
  assert.equal(forms[0]!.redirect_uri, "http://localhost:1455/auth/callback");
  await expectCallbackPortFree();
}

/** The listener answers an unknown path, the login then times out, and a throwing `openUrl` propagates. */
async function listenerAnswersBadRequestsAndTimesOut(): Promise<void> {
  const unhandled: unknown[] = [];
  const guard = (reason: unknown) => void unhandled.push(reason);
  process.on("unhandledRejection", guard);
  try {
    const nothing: AuthRequest = async () => assert.fail("no request is expected");
    const auth = new OpenAIAuth({ request: nothing, scheduler: realScheduler });
    let reply: string | undefined;
    await assert.rejects(
      auth.browserLogin(
        async () => {
          reply = await callbackExchange("GET /elsewhere HTTP/1.1\r\nHost: localhost:1455\r\n\r\n");
        },
        { timeoutMs: 300 },
      ),
      (error: unknown) => error instanceof AuthError && error.message === "OpenAI browser login timed out",
    );
    assert.equal(reply, callbackAnswer("404 Not Found", "Unknown callback path."));
    await expectCallbackPortFree();

    const cancelled = new Error("cancelled by user");
    await assert.rejects(
      auth.browserLogin(() => {
        throw cancelled;
      }),
      (error: unknown) => error === cancelled,
    );
    // Long enough for a stray rejection to be reported.
    await realScheduler.sleep(50);
    await expectCallbackPortFree();
  } finally {
    process.off("unhandledRejection", guard);
  }
  assert.deepEqual(unhandled, []);
}

/** `request` decodes JSON, returns a 302 unfollowed, and refuses a body over its limit. */
async function requestDecodesRefusesRedirectsAndCapsBodies(): Promise<void> {
  const server = await localServer((res, received) => {
    if (received.path === "/json") {
      res.writeHead(200, { "content-type": "application/json" });
      res.end('{"expires_in": 3600, "ratio": 1.5}');
    } else if (received.path === "/redirect") {
      res.writeHead(302, { location: "/json" });
      res.end('{"followed": false}');
    } else {
      res.writeHead(200);
      res.end(JSON.stringify({ pad: "x".repeat(2048) }));
    }
  });
  try {
    const decoded = await request("GET", server.origin + "/json", { headers: {}, timeoutMs: 2000 });
    assert.equal(Object.getPrototypeOf(decoded), HttpResponse.prototype);
    assert.equal(decoded.status, 200);
    assert.deepEqual(decoded.data, { expires_in: 3600n, ratio: 1.5 });

    const redirected = await request("GET", server.origin + "/redirect", { headers: {}, timeoutMs: 2000 });
    assert.deepEqual([redirected.status, redirected.data], [302, null]);

    await assert.rejects(
      request("GET", server.origin + "/big", { headers: {}, timeoutMs: 2000, bodyLimit: 1024 }),
      (error: unknown) =>
        error instanceof ProviderError &&
        error.kind === "protocol" &&
        error.message === "HTTP response is larger than 1024 bytes",
    );
    assert.deepEqual(
      server.received.map((each) => each.path),
      ["/json", "/redirect", "/big"],
    );
  } finally {
    await server.close();
  }
}

/** The device flow runs end to end through `request` against a local fake of OpenAI's endpoints. */
async function deviceFlowEndToEndOverHttp(): Promise<void> {
  let polls = 0;
  const server = await localServer((res, received) => {
    let status = 200;
    let body: unknown;
    if (received.path === "/api/accounts/deviceauth/usercode") {
      body = { device_auth_id: "device-id", user_code: "ABC-DEF", interval: 1 };
    } else if (received.path === "/api/accounts/deviceauth/token") {
      polls++;
      if (polls === 1) [status, body] = [403, { error: "pending" }];
      else body = { authorization_code: "auth-code", code_verifier: "server-verifier" };
    } else if (received.path === "/oauth/token") {
      body = { access_token: jwt("account-test"), refresh_token: "refresh-secret", expires_in: 3600 };
    } else {
      [status, body] = [404, {}];
    }
    res.writeHead(status, { "content-type": "application/json" });
    res.end(JSON.stringify(body));
  });
  try {
    const origins: string[] = [];
    // Every OpenAI URL goes to the local server instead.
    const local: AuthRequest = (method, url, options) => {
      const target = new URL(url);
      origins.push(target.origin);
      return request(method, server.origin + target.pathname + target.search, options);
    };
    const displayed: [string, string][] = [];
    const auth = new OpenAIAuth({ request: local, scheduler: realScheduler });
    const start = Date.now();
    const credentials = await auth.deviceLogin((url, code) => void displayed.push([url, code]), { timeoutMs: 10_000 });
    const elapsed = Date.now() - start;
    assert.deepEqual(displayed, [["https://auth.openai.com/codex/device", "ABC-DEF"]]);
    assert.ok(elapsed >= 900, `the poll interval was not waited: ${elapsed} ms`);
    assert.equal(credentials.accountId, "account-test");
    assert.equal(credentials.refreshToken, "refresh-secret");
    assert.ok(credentials.expiresAt >= start / 1000 + 3600 && credentials.expiresAt <= Date.now() / 1000 + 3600);
    assert.deepEqual(new Set(origins), new Set(["https://auth.openai.com"]));
    const sent = server.received;
    assert.deepEqual(
      sent.map((each) => [each.method, each.path]),
      [
        ["POST", "/api/accounts/deviceauth/usercode"],
        ["POST", "/api/accounts/deviceauth/token"],
        ["POST", "/api/accounts/deviceauth/token"],
        ["POST", "/oauth/token"],
      ],
    );
    for (const each of sent) assert.equal(each.headers["user-agent"], USER_AGENT);
    assert.equal(sent[0]!.headers["content-type"], "application/json");
    assert.deepEqual(JSON.parse(sent[0]!.body), { client_id: "app_EMoamEEZ73f0CkXaXp7hrann" });
    assert.deepEqual(JSON.parse(sent[1]!.body), { device_auth_id: "device-id", user_code: "ABC-DEF" });
    assert.equal(sent[3]!.headers["content-type"], "application/x-www-form-urlencoded");
    assert.deepEqual(Object.fromEntries(new URLSearchParams(sent[3]!.body)), {
      grant_type: "authorization_code",
      code: "auth-code",
      code_verifier: "server-verifier",
      client_id: "app_EMoamEEZ73f0CkXaXp7hrann",
      redirect_uri: "https://auth.openai.com/deviceauth/callback",
    });
  } finally {
    await server.close();
  }
}

/** The scenarios by name, in the order `main` runs them. */
export const SCENARIOS: Readonly<Record<string, () => Promise<void>>> = {
  "a connection's refresh is shared across processes": connectionRefreshIsSharedAcrossProcesses,
  "connections refresh in parallel across processes": connectionsRefreshInParallelAcrossProcesses,
  "a refresh killed before its write-back is bounded": refreshKilledBeforeWriteBackIsBounded,
  "addFrom copies a whole login after its source's refresh is killed": addFromAfterItsSourceRefreshIsKilled,
  "adds and refreshes across processes lose nothing": addsAndRefreshesAcrossProcessesLoseNothing,
  "browser login through the listener": browserLoginThroughTheListener,
  "listener answers bad requests and times out": listenerAnswersBadRequestsAndTimesOut,
  "request decodes, refuses redirects and caps bodies": requestDecodesRefusesRedirectsAndCapsBodies,
  "the device flow end to end over HTTP": deviceFlowEndToEndOverHttp,
};

/** Run every scenario, printing `{"name", "ok", "error"?}` per line; return how many failed. */
async function main(): Promise<number> {
  let failures = 0;
  for (const [name, run] of Object.entries(SCENARIOS)) {
    try {
      await run();
      console.log(JSON.stringify({ name, ok: true }));
    } catch (error) {
      failures++;
      const text = error instanceof Error ? (error.stack ?? error.message) : String(error);
      console.log(JSON.stringify({ name, ok: false, error: text }));
    }
  }
  return failures;
}

// `import.meta.main` doesn't exist on Node 22.
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  if (process.argv[2] === "child") {
    await connectionChild(JSON.parse(process.argv[3]!) as ConnectionJob);
  } else {
    // No process.exit: a leaked timer or socket then shows as a hang.
    process.exitCode = (await main()) ? 1 : 0;
  }
}
