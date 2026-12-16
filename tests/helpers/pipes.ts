/** Named pipes for tests of what reads one. */

import { execFileSync } from "node:child_process";
import { closeSync, constants, openSync, writeSync } from "node:fs";

/** A named pipe that has a writer. */
export interface TestPipe {
  readonly path: string;
  /** Write `text`, then close the writer unless `open`. */
  send(text: string, options?: { open?: boolean }): void;
  /** Close what is still open. */
  close(): void;
}

/** Make a named pipe at `path`. It keeps what is sent until a reader takes it, however late that comes. */
export function testPipe(path: string): TestPipe {
  execFileSync("mkfifo", [path]);
  // A reader that never reads: without one, opening the writer waits, and closing it drops what it sent.
  const open = new Set([openSync(path, constants.O_RDONLY | constants.O_NONBLOCK)]);
  const writer = openSync(path, "w");
  open.add(writer);
  const close = (fd: number) => {
    if (open.delete(fd)) closeSync(fd);
  };
  return {
    path,
    send: (text, options = {}) => {
      writeSync(writer, text);
      if (options.open !== true) close(writer);
    },
    close: () => [...open].forEach(close),
  };
}
