/** Rasterize the original author-provided SVG without modifying its content. */
import fs from 'node:fs/promises';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';

if (!process.env.RUNTIME_NODE_MODULES) throw new Error('Set RUNTIME_NODE_MODULES to the bundled Node packages.');
const require = createRequire(path.join(process.env.RUNTIME_NODE_MODULES, 'package.json'));
const sharp = require('sharp');
const dir = path.dirname(fileURLToPath(import.meta.url));
const source = path.join(dir, 'figures/world_model_schematic.svg');
const target = path.join(dir, 'figures/world_model_schematic.png');
const manifest = JSON.parse(await fs.readFile(path.join(dir, 'world_model_figure_manifest.json'), 'utf8'));
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
if (hash(await fs.readFile(source)) !== manifest.assets[0].sha256) throw new Error('Original source SVG hash changed.');
const png = await sharp(source, {density: 144}).png().toBuffer();
if (hash(png) !== manifest.assets[1].sha256) throw new Error('Rasterization differs from the checked-in export; review the Sharp runtime before replacing it.');
await fs.writeFile(target, png);
console.log(JSON.stringify({target, bytes: png.length, sha256: hash(png)}));
