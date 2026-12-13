// The browser talks only to this server; /api/* is proxied to the Python API, so no CORS setup is
// needed and the API address stays server-side. API_URL is read at build time.
const api = process.env.API_URL || "http://localhost:8000";

/** @type {import('next').NextConfig} */
export default {
  output: "standalone",
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${api}/:path*` }];
  },
};
