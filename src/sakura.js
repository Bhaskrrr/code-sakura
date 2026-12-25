import * as THREE from 'three';
import { SAKURA_PINKS, bend, root } from './flora.js';

function grow(pos, dir, len, r, depth = 0) {
  const end = pos.clone().addScaledVector(dir, len);
  branches.push({ pos, end, r, depth });
  if (depth >= 5) return crown.push(end);
  const forks = depth < 2 ? 4 : 2 + (depth % 2);
  for (let i = 0; i < forks; i++) {
    const spread = depth === 0 ? 0.82 : 0.54;
    grow(end, bend(dir, i, forks, spread),
         len * 0.74, r * 0.66, depth + 1);
  }
}

grow(root, UP, 2.35, 0.38);     // full crown
tree.wood({ bark: '#3b261f', moss: true });
tree.bloom({ pinks: SAKURA_PINKS, n: 42000 });
wind.scatter(petals, { swirl: 0.85, fall: true });
scene.render({ reflection: 0.72, bloom: 1.4 });
