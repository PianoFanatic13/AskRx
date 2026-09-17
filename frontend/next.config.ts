import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Silences a Turbopack warning: a package-lock.json in a parent directory
  // (outside this git repo) would otherwise make it guess the workspace
  // root incorrectly.
  turbopack: {
    root: __dirname,
  },
};

export default nextConfig;
