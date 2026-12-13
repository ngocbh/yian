/** The connections a run's start takes its defaults from, without a store file. */

import { SavedConnection } from "../../src/llm_clients/auth/common.ts";
import type { ConnectionStore, StoreState } from "../../src/llm_clients/auth/index.ts";
import { type ConnectionView, connectionView } from "../../src/llm_clients/connection.ts";

/**
 * Return the view of a store that holds a connection per entry of `models`, named after its provider, with
 * that default model, and of the environment variables `env`. The first is the overall default.
 */
export function savedView(models: Readonly<Record<string, string>>, env: Readonly<Record<string, string>> = {}): ConnectionView {
  const connections = Object.entries(models).map(([provider, model], index) => {
    const id = `c_${String(index + 1).padStart(32, "0")}`;
    return new SavedConnection({ name: provider, id, provider, method: "api_key", endpoint: "https://api.example.com/v1", model });
  });
  const state: StoreState = {
    connections,
    default: connections[0]?.name ?? null,
    providerDefaults: Object.fromEntries(connections.map(({ name }) => [name, name])),
    defaultEmbedding: null,
  };
  return connectionView({ read: () => state, showsKey: (_name) => false } as ConnectionStore, (name) => env[name]);
}
