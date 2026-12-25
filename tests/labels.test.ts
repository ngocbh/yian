/** The label checks a host makes before a run, and the child-flow toolkit makes through them. */

import { describe, expect, test } from "bun:test";

import { labelClashes, type LabelForm, labelRefusal, type LabelRefusalCode, labelsAlike } from "../src/labels.ts";

/** `text` in small capitals, as a text styler writes it (`ᴛʜᴇ ᴜꜱᴇʀ`). */
const SMALL_CAPITALS = "\u1d00\u0299\u1d04\u1d05\u1d07\ua730\u0262\u029c\u026a\u1d0a\u1d0b\u029f\u1d0d\u0274\u1d0f\u1d18\ua7af\u0280\ua731\u1d1b\u1d1c\u1d20\u1d21x\u028f\u1d22";
const small = (text: string) => text.toLowerCase().replace(/[a-z]/g, (letter) => SMALL_CAPITALS[letter.charCodeAt(0) - 97]!);

describe("labelRefusal", () => {
  test("a label that reads as it looks, and as no label only yian gives, isn't refused", () => {
    for (const label of ["yian-chat", "the user", "Olivia", "İpek", "Zoë", "Ané̀", "shell 1"]) {
      expect(labelRefusal(label)).toBeNull();
    }
  });

  test("each rule refuses with its code and the reason yian's errors give", () => {
    const refused: [string, LabelRefusalCode, string][] = [
      ["", "empty", "is empty"],
      ["yian​-chat", "invisible", "holds an invisible or control character (U+200B)"],
      ["theㅤuser", "invisible", "holds an invisible or control character (U+3164)"],
      ["yian  chat", "whitespace", "has whitespace at an end, doubled, or other than a space"],
      ["yian chat", "whitespace", "has whitespace at an end, doubled, or other than a space"],
      ["Oli̇via", "hidden_dot", "puts a dot above an i or j, which reads as the plain letter"],
      ["ı̇an", "hidden_dot", "puts a dot above an i or j, which reads as the plain letter"],
      ["Zoë̈", "double_mark", "holds the same mark twice on one letter, which shows as once"],
      ["Office", "reserved", "is reserved: nothing is signed yian or office"],
      ["уіаn", "reserved", "is reserved: nothing is signed yian or office"],
      ["oſſice", "reserved", "is reserved: nothing is signed yian or office"],
      ["Ada (via Bob)", "relay", "reads as a relay (<person>, via <employee>)"],
      ["Bob, ∨ia Ada", "relay", "reads as a relay (<person>, via <employee>)"],
      ["Review_Flow R2", "child", "reads as a child run's (<flow> r<n>)"],
      ["greet г3", "child", "reads as a child run's (<flow> r<n>)"],
      ["greet r1O", "child", "reads as a child run's (<flow> r<n>)"],
    ];
    for (const [label, code, reason] of refused) expect(labelRefusal(label)).toEqual({ code, reason });
  });

  test("a label only yian gives is refused in small capitals and with punctuation or a separator at its end", () => {
    const refused: [string, LabelRefusalCode][] = [
      [small("yian"), "reserved"],
      [small("Office"), "reserved"],
      ["office.", "reserved"],
      ["Yian?!", "reserved"],
      ["yian :", "reserved"],
      ["office-", "reserved"],
      ["office_", "reserved"],
      ["yian -", "reserved"],
      ["Yian\u2014.", "reserved"],
      [`${small("yian")}\uff01`, "reserved"],
      [`Bob, ${small("via")} Ada`, "relay"],
      [`greet ${small("r")}3`, "child"],
      ["greet r3.", "child"],
      ["greet r3_", "child"],
      // A dash at the end that looks like a digit.
      ["greet r\ufe31", "child"],
    ];
    for (const [label, code] of refused) expect([label, labelRefusal(label)?.code]).toEqual([label, code]);
  });

  test("a name that reads as `yian` or `office` only once its words are joined isn't refused", () => {
    for (const name of ["Yi An", "Yi-An", "yi-an", "yi_an", "Off Ice", "Yi\u0101n", "Yian Li", "Yi'an"]) {
      expect([name, labelRefusal(name)]).toEqual([name, null]);
    }
  });
});

describe("labelsAlike", () => {
  test("two labels read alike in the first form they share", () => {
    const pairs: [string, string, LabelForm][] = [
      ["the user", "The User", "folded"],
      ["Strauß", "STRAUSS", "folded"],
      ["Ada", "ＡＤＡ", "folded"],
      ["lena", "Іena", "skeleton"],
      ["yian-chat", "уіаn-сhаt", "skeleton"],
      ["Lucy", "lυcy", "folded_skeleton"],
      ["Kim", "ΚΙΜ", "upper_skeleton"],
    ];
    for (const [label, other, form] of pairs) {
      expect(labelsAlike(label, other)).toBe(form);
      expect(labelsAlike(other, label)).toBe(form);
    }
  });

  test("labels that differ only in small capitals, what separates the words or punctuation at the end read alike", () => {
    const user = [
      ...[small("the user"), "\u1d1b\u029c\u1d07 \u1d1cs\u1d07\u0280", "theuser", "the_user", "the-user", "THE\u2014USER", "the\u2212user"],
      ...["the user.", "the user,", "the user!", "the user?", "the user:", "the user;", "the user?!", "the user .", "the user\u2026"],
      // Full-width, and as Unicode's confusables read another script's: an Armenian and a Lisu full stop.
      ...["the user\uff0e", "the user\uff01", "the\uff3fuser", "the user\u0589", "the user\u2024"],
      // Together, and with a lookalike of another script.
      ...[`${small("the")}_${small("user")}.`, "Th\u0435-Us\u0435r!", "\u03a4\u0397\u0395_USER", "the user-.", "the user.-"],
      // Two signs no case folding gives: a Greek small capital rho, and a Cyrillic twe.
      "\ua68dhe user",
      // Loose whitespace, which a label may not hold but one of a host's people may.
      ...["the user ", " the  user", "\tthe\nuser"],
    ];
    for (const label of user) {
      expect([label, labelsAlike(label, "the user")]).toEqual([label, "bare_skeleton"]);
      expect([label, labelsAlike("the user", label)]).toEqual([label, "bare_skeleton"]);
      expect([label, labelsAlike(label, "The User")]).toEqual([label, "bare_skeleton"]);
    }
    // The cost: two people whose names differ only in where a word ends read alike.
    expect(labelsAlike("Ann Marie", "Annmarie")).toBe("bare_skeleton");
    expect(labelsAlike("li-ming", "liming")).toBe("bare_skeleton");
    expect(labelsAlike("\u1d29aul", "Paul")).toBe("bare_skeleton");
  });

  test("names that differ in an accent, or in other punctuation, don't read alike", () => {
    const apart = [
      ...[["Jos\u00e9", "Jose"], ["the \u00faser", "the user"], ["the use\u0155", "the user"], ["the \u016bser", "the user"]],
      ...[["C#", "C"], ["C++", "C"], ["O'Brien", "OBrien"], ["the.user", "the user"], ["(the user)", "the user"]],
      // A sign that is a letter of its word, though Unicode's confusables read it as punctuation.
      ...[["Xa\u0294", "Xa"], ["\u0930\u093e\u092e\u0903", "\u0930\u093e\u092e"], ["\u0645\u0640\u0645", "\u0645\u0645"]],
      // Labels with nothing but what is left out.
      ...[["-", "..."], ["?", "!"], ["_", "."]],
    ];
    for (const [label, other] of apart) expect([label, other, labelsAlike(label!, other!)]).toEqual([label, other, null]);
  });

  test("a number stays a word of its own, so numbered labels stay apart", () => {
    const apart = [
      ...[["helper-1", "helper-11"], ["helper 1", "helper-2"], ["r1 2", "r12"], ["r1_2", "r12"], ["a-1-2", "a-12"], ["2026-12-17", "2026-1-217"]],
      ...[["v1.2", "v12"], ["v1.2", "v1 2"], ["helper 1.5", "helper 15"], ["shell1 1", "shell 11"], ["shell 1", "shell1 1"]],
      // Where a word's last letter looks like a digit.
      ...[["shell 1", "shel 11"], ["Al 1", "A 11"], ["Team I 1", "Team 11"]],
      // Digits of another script, whose zero looks like a full stop.
      ...[["helper \u0661 \u0662", "helper \u0661\u0662"], ["helper \u0661\u0660", "helper \u0661"], ["helper \u06f1\u06f0.", "helper \u06f1"]],
    ];
    for (const [label, other] of apart) expect([label, other, labelsAlike(label!, other!)]).toEqual([label, other, null]);
    for (const [label, other] of [["helper-1", "helper 1"], ["helper1", "helper 1"], ["r1 2", "r1-2"], ["helper 1.", "Helper_1"], ["1a 2", "1 a-2"], ["helper\u2460", "helper-1"]]) {
      expect([label, other, labelsAlike(label!, other!)]).toEqual([label, other, "bare_skeleton"]);
    }
  });

  test("labels that don't look alike, or look alike only in the other case, don't read alike", () => {
    for (const [label, other] of [["Ian", "Lan"], ["Ada", "ΑΔΑ"], ["Bob", "Ьob"], ["Fiona", "ſiona"]]) {
      expect(labelsAlike(label!, other!)).toBeNull();
    }
  });
});

describe("labelClashes", () => {
  test("each label that reads as an earlier one is listed with the first it reads as, in order", () => {
    const labels = ["Ada", "Kim", "Bob", "ada", "ΚΙΜ", "ADA", "Ian", "Lan"];
    expect(labelClashes(labels)).toEqual([
      { index: 3, readsAs: 0, form: "folded" },
      { index: 4, readsAs: 1, form: "upper_skeleton" },
      { index: 5, readsAs: 0, form: "folded" },
    ]);
    const joined = ["li-ming", "helper 1", "liming", "helper 11", "Li Ming", "helper-1"];
    expect(labelClashes(joined)).toEqual([
      { index: 2, readsAs: 0, form: "bare_skeleton" },
      { index: 4, readsAs: 0, form: "bare_skeleton" },
      { index: 5, readsAs: 1, form: "bare_skeleton" },
    ]);
    expect(labelClashes([])).toEqual([]);
    expect(labelClashes(["Ada", "Bob"])).toEqual([]);
  });

  test("a list of 2,000 names is checked in linear time", () => {
    // Comparing each name with every earlier one would be quadratic. Compare 8x the names against
    // the fastest of three runs each, which keeps the check about growth, not the machine's speed.
    const fastest = (count: number) => {
      // Half the names, each in capitals: one clash each.
      const names = Array.from({ length: count / 2 }, (_, i) => `Person ${i} Ölçek`);
      const labels = [...names, ...names.map((name) => name.toUpperCase())];
      let best = Infinity;
      for (let i = 0; i < 3; i++) {
        const start = performance.now();
        expect(labelClashes(labels)).toHaveLength(count / 2);
        best = Math.min(best, performance.now() - start);
      }
      return best;
    };
    const small = fastest(2000);
    // Linear growth gives about 8x; quadratic gives about 64x.
    expect(fastest(16000) / Math.max(small, 1)).toBeLessThan(24);
  });
});
