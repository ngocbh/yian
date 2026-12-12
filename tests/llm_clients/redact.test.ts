/**
 * Redacting provider keys: `describe("redact")` redacts keys from text; `describe("scrub")` scrubs
 * them from errors, through `cause` chains, `AggregateError` members and string members.
 */

import { describe, expect, test } from "bun:test";

import { REDACTED as AUTH_REDACTED } from "../../src/llm/auth.ts";
import { ProviderError, scrubError } from "../../src/llm/errors.ts";
import { REDACTED, redactKey, redactKeys } from "../../src/llm_clients/redact.ts";

describe("redact", () => {
  test("the key and its masked fragments leave a chain's messages", () => {
    const key = "sk-sentinel-scrub-zqxw";
    const messages = [
      `Incorrect API key provided: ${key.slice(0, 8)}****${key.slice(-4)}.`,
      `wrapped: ${key}`,
      key,
    ].map((message) => redactKey(message, key));
    const text = messages.join("\n");
    for (const fragment of [key, key.slice(0, 8), "*" + key.slice(-4)]) {
      expect(text).not.toContain(fragment);
    }
    expect(messages).toEqual(["Incorrect API key provided: [REDACTED].", "wrapped: [REDACTED]", "[REDACTED]"]);
  });

  test("unrelated masks are left alone", () => {
    expect(redactKey("token ab****yz and **bold**", "sk-sentinel-zqxw")).toBe("token ab****yz and **bold**");
    expect(redactKey("anything", null)).toBe("anything");
  });

  test.each([
    ["run", "f".repeat(100_000)],
    ["single-stars", "ab*".repeat(33_000)],
    ["hex-blob", "0123456789abcdef".repeat(6_250) + "!"],
    ["dots", "a.".repeat(50_000)],
  ])("redaction is linear on long text: %s", (_name: string, text: string) => {
    const started = performance.now();
    redactKey(text, "sk-sentinel-scrub-zqxw");
    expect(performance.now() - started).toBeLessThan(500);
  });

  test("masked echoes need three visible characters", () => {
    const key = "sk-sentinel-scrub-zqxz";
    expect(redactKey("s**t, **z, and sk**", key)).toBe("s**t, **z, and sk**");
    expect(redactKey("sk***, ***xz, and ****qxz", key)).toBe("sk***, ***xz, and [REDACTED]");
    expect(redactKey("sk-***", key)).toBe("[REDACTED]");
  });

  test("a masked echo matching on one side only: a matching tail takes the whole head, a matching head keeps the tail", () => {
    const key = "sk-sentinel-scrub-zqxw";
    // Only the tail ends the key: the head goes too, a short key prefix with it.
    expect(redactKey("x file_v2...zqxw y", key)).toBe("x [REDACTED] y");
    expect(redactKey("x sk...zqxw y", key)).toBe("x [REDACTED] y");
    // Only the head begins the key: the tail stays, so up to two key characters may survive it.
    expect(redactKey("x sk-sen...file_v2 y", key)).toBe("x [REDACTED]file_v2 y");
    expect(redactKey("x sk-sen****xw y", key)).toBe("x [REDACTED]xw y");
  });

  test("a masked echo in another letter case is redacted, as the key itself is", () => {
    const key = "sk-sentinel-scrub-zqxw";
    for (const echo of ["SK-SENTI****ZQXW", "Sk-SeNtI...ZqXw", "***ZQXW", "SK-SEN…"]) {
      expect(redactKey(`provided: ${echo}.`, key)).toBe("provided: [REDACTED].");
    }
    // A key's non-ASCII letters match in either case too.
    expect(redactKey("provided: ÉCLAT-****.", "éclat-sentinel-zqxw")).toBe("provided: [REDACTED].");
    // Other masked text in any case is still left alone.
    expect(redactKey("token AB****YZ and **BOLD**", key)).toBe("token AB****YZ and **BOLD**");
  });

  test("masked echoes of a key with other characters are redacted whole", () => {
    const key = "sk.sentinel+scrub/zq.w";
    for (const echo of [`${key.slice(0, 8)}****${key.slice(-4)}`, `${key.slice(0, 9)}...`, `***${key.slice(-5)}`]) {
      expect(redactKey(`provided: ${echo}.`, key)).toBe("provided: [REDACTED].");
    }
  });

  test("each key leaves a chain's messages", () => {
    // Distinct prefixes and suffixes, so each masked echo matches only its own key.
    const first = "ak-first-sentinel-zqxw";
    const second = "sk-second-sentinel-yvkt";
    const messages = [
      `Incorrect API key provided: ${second.slice(0, 8)}****${second.slice(-4)}. Also ${first.slice(0, 8)}...${first.slice(-4)}`,
      `wrapped: ${first}`,
    ].map((message) => redactKeys(message, [first, second, null, undefined, ""]));
    const text = messages.join("\n");
    for (const fragment of [first, second, first.slice(0, 8), second.slice(0, 8), "." + first.slice(-4), "*" + second.slice(-4)]) {
      expect(text).not.toContain(fragment);
    }
    expect(messages).toEqual(["Incorrect API key provided: [REDACTED]. Also [REDACTED]", "wrapped: [REDACTED]"]);
  });

  test("a containing key is redacted whole", () => {
    const text = redactKeys("rejected abcdefgh-longer-1234 here", ["abcdefgh", "abcdefgh-longer-1234"]);
    expect(text).toBe("rejected [REDACTED] here");
    expect(text).not.toContain("-longer-1234");
  });

  test("a key's base64 copy goes whole: the characters that mix its bits with others and the padding go too", () => {
    // 17 bytes, so its base64 ends in "o=": the "o" holds the key's last 4 bits.
    const key = "sk-sentinel-zqxwz";
    expect(redactKey("provided: c2stc2VudGluZWwtenF4d3o=.", key)).toBe("provided: [REDACTED].");
    // After a user name, as a Basic credential holds it; the characters of the name alone stay.
    expect(redactKey("Basic dXNlcjpzay1zZW50aW5lbC16cXh3eg== rejected", key)).toBe("Basic dXNlcj[REDACTED] rejected");
    expect(redactKey("Basic dXNlcjpzay1zZW50aW5lbC16cXh3eg rejected", key)).toBe("Basic dXNlcj[REDACTED] rejected");
    const short = "sk-sentinel-zqxw";
    expect(redactKeys("Basic dXNyOnNrLXNlbnRpbmVsLXpxeHc= rejected", [short])).toBe("Basic dXNyO[REDACTED] rejected");
  });

  test("encoded and masked echoes of keys with /, a space, ~, ], \\, [ and ^ are removed", () => {
    const key = "sk/sent inel~scr]ub-zqxw";
    const json = JSON.stringify(key).slice(1, -1).replaceAll("/", "\\/");
    expect(json).toBe("sk\\/sent inel~scr]ub-zqxw");
    expect(redactKey(`body: {"key": "${json}"}`, key)).toBe(`body: {"key": "[REDACTED]"}`);
    expect(redactKey("GET /v1?key=sk%2Fsent%20inel~scr%5Dub-zqxw", key)).toBe("GET /v1?key=[REDACTED]");
    expect(redactKey(`provided: ${key.slice(0, 8)}****${key.slice(-4)}.`, key)).toBe("provided: [REDACTED].");

    // The masked head and tail both hold characters a character class must escape.
    const other = "sk\\se[nt^inel-z\\q^w";
    expect(redactKey(`plain: ${other}`, other)).toBe("plain: [REDACTED]");
    expect(redactKey(`body: {"key": "sk\\\\se[nt^inel-z\\\\q^w"}`, other)).toBe(`body: {"key": "[REDACTED]"}`);
    expect(redactKey("GET /v1?key=sk%5Cse%5Bnt%5Einel-z%5Cq%5Ew", other)).toBe("GET /v1?key=[REDACTED]");
    expect(redactKey(`provided: ${other.slice(0, 8)}****${other.slice(-4)}.`, other)).toBe("provided: [REDACTED].");
  });

  test("masked echoes with ... and … are removed", () => {
    const key = "sk-sentinel-scrub-zqxw";
    expect(redactKey(`a ${key.slice(0, 9)}... b …${key.slice(-4)} c ${key.slice(0, 6)}…`, key)).toBe(
      "a [REDACTED] b [REDACTED] c [REDACTED]",
    );
  });

  test("a key with astral characters counts visible characters in code points", () => {
    const key = "sk-sentinel-zq\u{1F600}\u{1F389}";
    // Two astral characters are four UTF-16 units but only two visible characters.
    expect(redactKey("x ***\u{1F600}\u{1F389} y", key)).toBe("x ***\u{1F600}\u{1F389} y");
    expect(redactKey("x ***q\u{1F600}\u{1F389} y", key)).toBe("x [REDACTED] y");
    expect(redactKey("x sk-senti**** y", key)).toBe("x [REDACTED] y");
    expect(redactKey("x \u{1F600}\u{1F389}****", "\u{1F600}\u{1F389}abc")).toBe("x \u{1F600}\u{1F389}****");
    expect(redactKey("x \u{1F600}\u{1F389}a****", "\u{1F600}\u{1F389}abc")).toBe("x [REDACTED]");
  });

  test("null, undefined and empty keys are ignored", () => {
    const text = "provided: sk-***";
    for (const key of [null, undefined, ""]) expect(redactKey(text, key)).toBe(text);
    expect(redactKeys(text, [null, undefined, ""])).toBe(text);
    expect(redactKey("", "sk-sentinel")).toBe("");
  });

  test("REDACTED is llm/auth.ts's marker", () => {
    expect(REDACTED).toBe(AUTH_REDACTED);
  });
});

/**
 * Return the stacks of `error` and each of its causes, as a traceback shows a chain. Bun
 * builds a stack on its first read, so tests read the stacks before scrubbing too, as a logger may
 * have; the scrub then has to rewrite them.
 */
function traceback(error: unknown): string {
  const parts: string[] = [];
  for (let current = error; current instanceof Error; current = current.cause) parts.push(String(current.stack));
  return parts.join("\n");
}

describe("scrub", () => {
  const KEY = "sk-sentinel-scrub-zqxw";

  test("the key and its masked fragments leave a chain", () => {
    const inner = new Error(`Incorrect API key provided: ${KEY.slice(0, 8)}****${KEY.slice(-4)}.`);
    const error = new Error(KEY, { cause: new Error(`wrapped: ${KEY}`, { cause: inner }) });
    expect(traceback(error)).toContain(KEY);
    scrubError(error, (text) => redactKey(text, KEY));
    const text = traceback(error);
    for (const fragment of [KEY, KEY.slice(0, 8), "*" + KEY.slice(-4)]) expect(text).not.toContain(fragment);
    expect(text).toContain("Incorrect API key provided: [REDACTED].");
    expect(text).toContain("wrapped: [REDACTED]");
  });

  test("aggregate members are reached", () => {
    const member = new Error(`member ${KEY}`);
    const group = new AggregateError([member, `note ${KEY.slice(0, 8)}***`], "group");
    expect(traceback(group) + traceback(member)).toContain(KEY);
    scrubError(group, (text) => redactKey(text, KEY));
    const text = [traceback(group), traceback(member), group.errors[1]].join("\n");
    expect(text).not.toContain(KEY);
    expect(text).not.toContain(KEY.slice(0, 8));
    expect(group.errors[1]).toBe("note [REDACTED]");
  });

  test("errors it cannot rewrite are skipped", () => {
    const deepest = new Error(`deepest ${KEY}`);
    const frozen = Object.freeze(new Error("frozen", { cause: deepest }));
    const broken = new Error(`broken ${KEY}`, { cause: frozen });
    // The stack is built before the message breaks, so it holds the key.
    expect(broken.stack).toContain(KEY);
    Object.defineProperty(broken, "message", {
      get() {
        throw new Error("no message");
      },
    });
    const strings = Object.assign(new Error(`strings ${KEY}`, { cause: broken }), { errors: { member: `text ${KEY}` } });
    const number = Object.assign(new Error(`number ${KEY}`, { cause: strings }), { errors: 5 });
    expect(traceback(number)).toContain(KEY);
    scrubError(number, (text) => redactKey(text, KEY));
    for (const error of [number, strings, deepest]) {
      expect(error.message).not.toContain(KEY);
      expect(error.message).toContain(REDACTED);
    }
    for (const error of [number, strings, broken, deepest]) {
      expect(String(error.stack)).not.toContain(KEY);
      expect(String(error.stack)).toContain(REDACTED);
    }
  });

  test("a ProviderError message is rewritten", () => {
    const error = new ProviderError("auth", `Incorrect API key provided: ${KEY.slice(0, 8)}****${KEY.slice(-4)}.`);
    scrubError(error, (text) => redactKey(text, KEY));
    expect(error.message).toBe("Incorrect API key provided: [REDACTED].");
  });

  test("each key leaves a chain", () => {
    // Distinct prefixes and suffixes, so each masked echo matches only its own key.
    const first = "ak-first-sentinel-zqxw";
    const second = "sk-second-sentinel-yvkt";
    const inner = new Error(
      `Incorrect API key provided: ${second.slice(0, 8)}****${second.slice(-4)}. Also ${first.slice(0, 8)}...${first.slice(-4)}`,
    );
    const error = new Error(`wrapped: ${first}`, { cause: inner });
    expect(traceback(error)).toContain(first);
    scrubError(error, (text) => redactKeys(text, [first, second, null, undefined, ""]));
    const text = traceback(error);
    for (const fragment of [first, second, first.slice(0, 8), second.slice(0, 8), "." + first.slice(-4), "*" + second.slice(-4)]) {
      expect(text).not.toContain(fragment);
    }
    expect(text).toContain("wrapped: [REDACTED]");
    expect(text).toContain("Incorrect API key provided: [REDACTED]. Also [REDACTED]");
  });

  test("a containing key is redacted whole", () => {
    const [short, long] = ["abcdefgh", "abcdefgh-longer-1234"];
    const error = new Error(`rejected ${long} here`);
    expect(error.stack).toContain(long);
    scrubError(error, (text) => redactKeys(text, [short, long]));
    expect(error.message).toBe("rejected [REDACTED] here");
    expect(String(error.stack)).not.toContain("-longer-1234");
  });
});
