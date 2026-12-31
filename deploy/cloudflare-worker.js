// Serves the chat website at a custom domain (e.g. lawgpt.dworld.store) by passing every request
// through to the Modal web endpoint. Works on any Modal plan (Modal's own custom domains need a
// Team plan). Streaming answers (text/event-stream) pass straight through.
//
// Deploy: Cloudflare dashboard -> Workers -> create "lawgpt-proxy" with this code, then add the
// custom domain lawgpt.dworld.store to it (the zone must be on Cloudflare). Afterwards set
// SITE_URL=https://lawgpt.dworld.store in the Modal secret `legal-webapp` and redeploy the website.

const ORIGIN = "https://pdar7103-ligal--legal-chat-web-web.us-east.modal.run";

export default {
  async fetch(request) {
    const url = new URL(request.url);
    const target = ORIGIN + url.pathname + url.search;
    const headers = new Headers(request.headers);
    headers.set("X-Forwarded-Host", url.host);
    headers.set("X-Forwarded-Proto", "https");
    const init = { method: request.method, headers, redirect: "manual" };
    if (!["GET", "HEAD"].includes(request.method)) init.body = request.body;
    const res = await fetch(target, init);
    // A redirect from the origin points at the modal.run host: rewrite it to the custom domain.
    const location = res.headers.get("Location");
    if (location && location.startsWith(ORIGIN)) {
      const out = new Response(res.body, res);
      out.headers.set("Location", location.replace(ORIGIN, url.origin));
      return out;
    }
    return res;
  },
};
