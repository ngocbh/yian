/** The settings saved with a provider key: organization, project and headers. */

import { afterEach, describe, expect, test } from "bun:test";

import { BUILTIN, install } from "../../src/defaults.ts";
import {
  OPENAI_REFUSED_HEADER_NAMES,
  openaiIdHeaders,
  REFUSED_HEADER_NAMES,
  validateHeaderName,
  validateHeaders,
  validateHeaderValue,
  validateOrganization,
} from "../../src/llm_clients/connection_settings.ts";

afterEach(() => install(BUILTIN));

const GATEWAY = "gw-secret-91c4e2";
const CREDENTIAL_NAMES = ["Authorization", "Proxy-Authorization", "x-api-key", "api-key", "x-goog-api-key"];
const TRANSPORT_NAMES = ["Host", "Content-Length", "Transfer-Encoding", "Connection", "Content-Type"];

/** Return the error `run` throws, failing the test if it throws none. */
function thrown(run: () => unknown): Error {
  try {
    run();
  } catch (error) {
    return error as Error;
  }
  throw new Error("expected a throw");
}

/** Assert that `provider`'s `headers` are refused with `part` and that no value is echoed; return the message. */
function refused(part: string, headers: unknown, provider = "openai"): string {
  const error = thrown(() => validateHeaders(headers, provider));
  expect(error).toBeInstanceOf(RangeError);
  expect(error.message).toContain(part);
  expect(error.message).not.toContain(GATEWAY);
  return error.message;
}

test("valid settings are kept", () => {
  const headers = { "X-Gateway": GATEWAY, "X-Trace": "a b\tc" };
  expect(validateHeaders(headers, "openai")).toEqual(headers);
  expect(validateHeaders({}, "openai")).toEqual({});
  expect(validateOrganization("org-abc123", "organization")).toBe("org-abc123");
  expect(validateOrganization("proj_XYZ", "project")).toBe("proj_XYZ");
});

test("credential header names are refused for every provider", () => {
  const spellings = [
    (name: string) => name,
    (name: string) => name.toLowerCase(),
    (name: string) => name.toUpperCase(),
  ];
  for (const provider of ["openai", "deepseek", "anthropic", "google", "azure"]) {
    for (const name of CREDENTIAL_NAMES) {
      for (const spell of spellings) {
        refused("yian sends the credential itself", { [spell(name)]: GATEWAY }, provider);
      }
    }
  }
});

test.each(TRANSPORT_NAMES)("transport header name %s is refused", (name) => {
  refused("yian's client sets it", { [name.toLowerCase()]: GATEWAY }, "deepseek");
});

test.each(["OpenAI-Organization", "openai-project"])("openai id header %s is refused for openai only", (name) => {
  refused("save the id as the login's organization or project", { [name]: GATEWAY });
  expect(validateHeaders({ [name]: "proj-1" }, "deepseek")).toEqual({ [name]: "proj-1" });
});

test("duplicate names by case are refused", () => {
  // Either may come first: the check must ignore the case of both the name and the names before it.
  refused("header x-gateway is given more than once", { "X-Gateway": GATEWAY, "x-gateway": GATEWAY });
  refused("header X-Gateway is given more than once", { "x-gateway": GATEWAY, "X-Gateway": GATEWAY });
});

const NOT_TOKENS = ["", "X Gateway", "X:Gateway", "X-Gätway", "X\nY", "(x)"];

test.each(NOT_TOKENS)("name %p that is not a token is refused", (name) => {
  const text = refused("HTTP token", { [name]: GATEWAY });
  if (name) expect(text).not.toContain(name);
});

test.each([
  `${GATEWAY}\r`,
  `${GATEWAY}\nX-Evil: 1`,
  `${GATEWAY}\x00`,
  `${GATEWAY}\x01`,
  `${GATEWAY}\x7f`,
  `${GATEWAY}é`,
  ` ${GATEWAY}`,
  `${GATEWAY} `,
  `${GATEWAY}\t`,
  "",
])("bad header value %p is refused", (value) => {
  refused("visible ASCII", { "X-Gateway": value });
});

test("header value and count caps", () => {
  install({ ...BUILTIN, maxHeaderValueChars: 10, maxConnectionHeaders: 2 });
  expect(validateHeaders({ A: "x".repeat(10), B: "y" }, "openai")).toEqual({ A: "x".repeat(10), B: "y" });
  const over = "secret-val!";
  const text = refused("at most 10 characters", { A: over });
  expect(text).not.toContain(over);
  refused("at most 2 headers", { A: "1", B: "2", C: "3" });
});

test("header names share the value cap", () => {
  install({ ...BUILTIN, maxHeaderValueChars: 10 });
  expect(validateHeaders({ ["X".repeat(10)]: "1" }, "openai")).toEqual({ ["X".repeat(10)]: "1" });
  const longName = "X-Long-Name";
  const text = refused("header names must be at most 10 characters", { [longName]: "1" });
  expect(text).not.toContain(longName);
});

test.each(["organization", "project"])("%s values", (field) => {
  install({ ...BUILTIN, maxOrganizationChars: 8 });
  expect(validateOrganization("org-1234", field)).toBe("org-1234");
  const long = "org-45678";
  expect(thrown(() => validateOrganization(long, field)).message).toBe(`${field} must be at most 8 characters`);
  for (const bad of ["", "org 1", "org\n1", "orgé", "org\x7f"]) {
    expect(() => validateOrganization(bad, field)).toThrow("visible ASCII");
  }
});

test("refused name tables are lowercase", () => {
  expect(new Set(Object.keys(REFUSED_HEADER_NAMES))).toEqual(
    new Set([...CREDENTIAL_NAMES, ...TRANSPORT_NAMES].map((name) => name.toLowerCase())),
  );
  expect(new Set(Object.keys(OPENAI_REFUSED_HEADER_NAMES))).toEqual(
    new Set(["openai-organization", "openai-project"]),
  );
});

test("module functions return valid input and throw RangeError", () => {
  expect(validateHeaderName("X-Gateway", "openai")).toBe("X-Gateway");
  expect(validateHeaderName("OpenAI-Project", "deepseek")).toBe("OpenAI-Project");
  expect(validateHeaderValue("X-Gateway", GATEWAY)).toBe(GATEWAY);
  expect(validateHeaders({ "X-A": "1", "X-B": "2" }, "openai")).toEqual({ "X-A": "1", "X-B": "2" });
  expect(validateOrganization("org-1", "project")).toBe("org-1");
  for (const call of [
    () => validateHeaderName("OpenAI-Project", "openai"),
    () => validateHeaderName(3, null),
    () => validateHeaderValue("X-Gateway", 3),
    () => validateHeaders(["X-A"], null),
    () => validateOrganization(null, "organization"),
  ]) {
    expect(call).toThrow(RangeError);
  }
});

test("openaiIdHeaders maps the ids to their headers", () => {
  expect(openaiIdHeaders("org-abc123", "proj_XYZ")).toEqual({
    "OpenAI-Organization": "org-abc123",
    "OpenAI-Project": "proj_XYZ",
  });
  expect(Object.keys(openaiIdHeaders("org-abc123", "proj_XYZ"))).toEqual(["OpenAI-Organization", "OpenAI-Project"]);
  expect(openaiIdHeaders(null, "proj_XYZ")).toEqual({ "OpenAI-Project": "proj_XYZ" });
  expect(openaiIdHeaders(null, null)).toEqual({});
  const error = thrown(() => openaiIdHeaders("org-abc123", "proj secret"));
  expect(error).toBeInstanceOf(RangeError);
  expect(error.message).toContain("project must be non-empty");
  expect(error.message).not.toContain("proj secret");
});

describe("edge cases", () => {
  test("a non-string header value is refused without echo", () => {
    const error = thrown(() => validateHeaders({ "X-V": 2024 }, "openai"));
    expect(error).toBeInstanceOf(RangeError);
    expect(error.message).toBe("header X-V value must be a string");
    expect(error.message).not.toContain("2024");
  });

  test("a __proto__ header name stays an own key of the result", () => {
    const headers: unknown = JSON.parse('{"__proto__": "v1"}');
    const checked = validateHeaders(headers, "openai");
    expect(Object.hasOwn(checked, "__proto__")).toBe(true);
    expect(Object.keys(checked)).toEqual(["__proto__"]);
    expect(Object.getPrototypeOf(checked)).toBe(Object.prototype);
  });

  test("an undefined entry is skipped and not counted for the header cap", () => {
    install({ ...BUILTIN, maxConnectionHeaders: 1 });
    expect(validateHeaders({ "X-A": "1", "X-B": undefined }, null)).toEqual({ "X-A": "1" });
    expect(() => validateHeaders({ "X-A": "1", "X-B": "2" }, null)).toThrow("at most 1 headers");
  });

  test("lengths count code points", () => {
    install({ ...BUILTIN, maxOrganizationChars: 2, maxHeaderValueChars: 2 });
    // Two emoji are four UTF-16 units but two code points: within the cap, refused as non-ASCII.
    expect(() => validateOrganization("😀😀", "organization")).toThrow("non-empty visible ASCII");
    expect(() => validateOrganization("😀😀😀", "organization")).toThrow("organization must be at most 2 characters");
    expect(() => validateHeaderValue("X-A", "😀😀")).toThrow("non-empty visible ASCII");
    expect(() => validateHeaderName("😀😀", null)).toThrow("HTTP tokens");
    expect(() => validateHeaderName("😀😀😀", null)).toThrow("header names must be at most 2 characters");
  });

  test("for a string name the length check runs before the token check", () => {
    install({ ...BUILTIN, maxHeaderValueChars: 3 });
    expect(() => validateHeaderName("X Y-Long", null)).toThrow("header names must be at most 3 characters");
    expect(() => validateHeaderName("X Y", null)).toThrow("HTTP tokens");
  });

  test("constructor and toString are ordinary header names", () => {
    expect(validateHeaderName("constructor", "openai")).toBe("constructor");
    expect(validateHeaderName("toString", null)).toBe("toString");
    expect(validateHeaders({ constructor: "a", toString: "b" }, "openai")).toEqual({ constructor: "a", toString: "b" });
  });
});
