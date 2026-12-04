const fs = require("node:fs"), path = require("node:path");
const [root, destination] = process.argv.slice(2);
const web = path.join(root, "web");
fs.mkdirSync(destination, {recursive:true});
require(path.join(web,"node_modules/esbuild")).buildSync({
  entryPoints:[path.join(__dirname,"practice.tsx")],outfile:path.join(destination,"practice.js"),
  bundle:true,minify:true,format:"esm",jsx:"automatic",define:{"process.env.NODE_ENV":'"production"'},
  nodePaths:[path.join(web,"node_modules")],
  alias:{"eightzoom-table":path.join(web,"src/components/PokerTable.tsx"), "eightzoom-format":path.join(web,"src/poker.ts")},
});
