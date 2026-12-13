/** A sign-in server that replaces a refresh token as soon as it is sent one, and answers later. */

/** The expired subscription of `account`, as `seedLogin` saves it, that the server refreshes. */
export const EXPIRED = { accessToken: "at-old", refreshToken: "rt-old", expiresAt: 1, accountId: "acct" };

/**
 * The server, as the process's `fetch`: `asked` resolves once it has the old refresh token, which is
 * spent from then on, and `answer()` sends the new one, `rt-new`. A request aborted before then fails.
 */
export function slowRefresh(): {
  readonly asked: Promise<void>;
  answer(): void;
  fetch(input: string | URL | Request, init?: RequestInit): Promise<Response>;
} {
  const asked = Promise.withResolvers<void>();
  const answered = Promise.withResolvers<void>();
  const claims = { "https://api.openai.com/auth": { chatgpt_account_id: EXPIRED.accountId } };
  const access = `x.${Buffer.from(JSON.stringify(claims)).toString("base64url")}.x`;
  return {
    asked: asked.promise,
    answer: answered.resolve,
    async fetch(input, init) {
      const sent = new URLSearchParams(String(init?.body)).get("refresh_token");
      if (sent !== EXPIRED.refreshToken) throw new Error(`not the refresh: ${input instanceof Request ? input.url : input}`);
      asked.resolve();
      await new Promise<void>((resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(init.signal!.reason), { once: true });
        void answered.promise.then(resolve);
      });
      return Response.json({ access_token: access, refresh_token: "rt-new", expires_in: 3600 });
    },
  };
}
