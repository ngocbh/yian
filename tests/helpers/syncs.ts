/**
 * Whether the tests' syncs reach the disk. A run log syncs each record it appends, and on a network disk whole test
 * files did little but wait for that, so the preload and the conformance runner start with `skipSyncs`. No check can
 * tell: none cuts the power, and what one process wrote is there for every other to read, synced or not.
 *
 * A file about code that syncs puts the real call back, with `beforeAll(realSyncs)` and `afterAll(skipSyncs)`, since
 * only that refuses a closed or a wrong descriptor. To check that a sync is made, and when, spy on `fs.fsyncSync`,
 * which sees each call in any file. SQLite and a child process always sync.
 */
import fs from "node:fs";

const { fsyncSync } = fs;

/** Make `fs.fsyncSync` do nothing. */
export function skipSyncs(): void {
  fs.fsyncSync = () => {};
}

/** Make `fs.fsyncSync` sync again. */
export function realSyncs(): void {
  fs.fsyncSync = fsyncSync;
}
