# Strata — fork `local/fractal-qwen4`

Fork local de [Strata](https://github.com/Niko1221/Strata) (upstream Niko1221) — branche `local/fractal-qwen4`, poussée sur origin (fork `gdelaunay/Strata`) avec go explicite — **jamais vers upstream** (remote `upstream` en push DISABLED). Base : tag `v0.2.42` (commit `64056e7d7`, engine 0.1.94, HIP). But : optimiser le moteur pour le setup ci-dessous. Tous les patchs sont **opt-in** : inactifs sans leur variable d'env `STRATA_*`, défauts upstream préservés.

## Setup cible

- **CPU / RAM** : i7-10700K · 32 Go DDR4-2400
- **GPU** : 2× AMD RDNA2 **gfx1032** — RX 6600 8 Go (device HIP 0) + RX 6600 XT 8 Go (device HIP 1)
- **OS** : Windows, WDDM · stockage NVMe
- **Modèle servi** : Qwen4-35B-A3B (GSQ-RCO IQ3_XXS), shape `q4_lite`, en dual 2× (`--gpu 0,1`). La shape `glimmer` (Muse) tourne sur un build upstream sans patch local.

## A. Usage — profil de prod

Launch : `strata serve --profile <config>` (port 8081) ou via le proxy llama-swap (port 9292) ; la config porte les args engine et les env.

- **Dual 2×** : `--gpu 0,1`, split auto selon la VRAM libre (K=24 observé : 6600 = couches 0-23, XT = couches 24-39 + tête + draft MTP).
- **Contexte 256k** : `--max-context 262144` + `STRATA_ARENA_PIN_GIB=2` (**obligatoire en 2×** : sans lui le launch crash — error 719 ; PIN ≥ 7 crash aussi) + keep-free RAM 4 GiB + `STRATA_PIN_RESERVE_MIB=256` + `STRATA_ARENA_RAM_WAIT_S=90`. Viser ≥ 20 Go de RAM dispo au launch.
- **`STRATA_RDNA2_PERF=0` obligatoire** : le preset RDNA2 upstream coûte ~40 % de décodé sur gfx1032. Ne jamais poser `STRATA_WDDM_BUDGET=0` ; éviter `STRATA_SPLIT_OVERLAP=1` (régime MTP dégradé).
- **Prefill** : `--prefill-pipe 768` + table rocBLAS (`STRATA_ROCBLAS_TUNING`, version-lockée rocBLAS 5.8.0.8faffed0f — à régénérer si la DLL change).
- **KV** : `--kv int8`, kv-resident auto (16384) — agrandir la fenêtre ne paie pas.
- **MTP** : `--layer-split 24`, vocab drafter FR 56k (`--mtp-draft-vocab`) + tête draft Q4 (`--mtp-q4 head`), `qwen4_mtp_spec: 4`.
- **Table PLE** : BF16 active (hard link `00002-of-00002.gguf`). Q8_0 testée le 2026-12-31 puis non retenue (arbitrage utilisateur : gain prefill modeste +2-5 % selon régime, décodé neutre dans le bruit) — fichier Q8 conservé, détail : `MESURES-STRATA.md` § campagne 2026-12-31.
- **Envs de config** : `STRATA_GFX103_DEFAULTS=0`, `STRATA_GFX103_FAST_DEFAULTS=0`, `STRATA_KV_AUTO_RESIDENT=0`, `STRATA_IQ_SUB64=1`, `STRATA_HC_Q8=1`, `STRATA_HC_Q8_DROP_BF16=1`, `STRATA_TSUM=1` + les envs des patchs du fork et les envs upstream activés (section B) + args `--short-read 256 --lookup-max-t 8 --pipeline-windows 2`.

**Perfs de référence** (profil actuel = table BF16 — mesures du 2026-12-30, 3 runs valides chacune) :

- **Mesure standard** (prompt 12 998 tokens) : prefill **1382,7 tok/s** · décodé brut **112,4 tok/s** (normalisé ≈ 120,9) · ms/fen **21,96**.
- **Décode max** (prompt court, 517 tokens) : normalisé **127,9 tok/s** (117,3-129,7) · brut 110,3 tok/s · p MTP 0,614 · ms/fen 21,23 — le contexte long coûte ≈ −5,5 % de décodé.
- **Prefill max** (prompt 202 532 tokens) : **1756,5 tok/s** (1737,0-1757,7) · décodé à 200k : brut 78,5 tok/s (normalisé 88,3).

Toute comparaison ultérieure se fait contre ces chiffres. Campagne table Q8_0 du 2026-12-31 (testée puis non retenue, arbitrage utilisateur) : référence standard Q8 mesurée 1397,7 / 108,2 tok/s — détail et comparaison A/B dans `MESURES-STRATA.md` § campagne 2026-12-31.

## B. Contenu du fork

36 commits au-dessus de `v0.2.42`, tous défaut off :

**Correctifs structurels** — édition de liens Windows HIP (`mem_get_info`) ; ouverture du chemin sub64 IQ sur HIP (`STRATA_IQ_SUB64`) ; extension du skip HC_Q8 aux layer splits multi-GPU (`STRATA_HC_Q8_DROP_BF16`, env nouveau, ~676 Mo rendus au cache experts) ; instrumentation du decode timing.

**Noyaux et chemins RDNA2/gfx103x ajoutés par le fork** (derrière leur env) :

| Env | Rôle |
|---|---|
| `STRATA_PREFILL_BLOCK_STREAM=16` | experts streame du prefill copiés par blocs (1 DMA + 2 events par bloc au lieu d'un par expert) |
| `STRATA_PF_I8_SLIM=1` | tampons FP16 du prefill dimensionnés pour l'int8 (~190 Mo rendus au cache experts par carte) |
| `STRATA_REFILL_FAST=1` | les slots de cache prêtés au prompt reviennent par blocs |
| `STRATA_PATTN_RDNA2=1` | attention QSA du prompt pour gfx103x, une vague par chunk |
| `STRATA_GDN_RDNA2=1` | récurrence GDN du prompt, une vague par 32 colonnes d'état |
| `STRATA_PF_KEEP_F16=1` | les readers du prompt prennent les résultats FP16 rocBLAS tels quels |
| `STRATA_PF_EXPERT_RDNA2=1` | produits int8 des experts sans shared memory |
| `STRATA_RDNA2_MMVQ=1` | projections denses de Qwen4 écrites pour RDNA2 |
| `STRATA_GR_Q8_RDNA2=1` | lecture hyper-connexion avec ses loads en vol |
| `STRATA_VERIFY_DEVICE_HITS=1` | ouvert au layer split : chaque carte trie ses experts résidents depuis sa copie de la table |
| `STRATA_ADAPT_BLOCKS=1` | swaps d'experts d'un round via les blocs pinnés, les deux cartes à la fois |
| `STRATA_DATTN_RDNA2=1` (+ `STRATA_ATTN_MERGE_V2=1`) | attention decode/draft pour gfx103x, une vague par chunk |
| `STRATA_MTP_HC_Q8=1` | hyper-connexions de la couche draft lues en Q8_0 |
| `STRATA_FUSE_LAUNCHES=2` | steps indépendants d'une couche de decode partageant un launch |
| `STRATA_HEAD_PLANES=1` | tête de sortie en deux passes |
| `STRATA_PW_DEVICE_HITS=1` | la carte planifie ses hits avec `--pipeline-windows` |
| `STRATA_ASIDE=8192` | une courte requête d'une autre conversation ne coûte plus sa K/V à la longue (env nouveau) |
| `STRATA_REPLY_IDS=1` | la réponse revient dans l'historique avec les tokens écrits (env nouveau, requiert un patch côté serveur) |

**Envs upstream simplement activés en prod** (aucun code fork) : `STRATA_KV_PREFETCH=1`, `STRATA_IO_THREADS=16`, `STRATA_HEAD_MIX_MULTI=1`, `STRATA_KV_STREAM_FAST=1`, `STRATA_SPLIT_COMMIT_ASYNC=1`, `STRATA_PIPELINE_HIT_MIN=0.35`, `STRATA_PIPELINE_LAZY_CHAIN=1`, `STRATA_PIPELINE_LOOKUP_RUN=1`, `STRATA_PF_ALIAS=1` + args `--short-read 256 --lookup-max-t 8 --pipeline-windows 2`.

Le reste de l'historique du fork = patchs expérimentaux **écartés** (régression, banc ou sans apport) : toujours présents dans le code, inertes sans leur env.

## C. Engines déployés, pins et rollback (état machine, rév. 2026-12-31)

**Sélecteur** : champ `engine.pinned` de `…\AppData\Local\Strata\components\shapes\<shape>\.updates\state.json`.
`strata components engines` liste l'état, `strata components use <version>` change le pin,
**`strata update` remet le newest en usage**. Shape glimmer : le CLI n'accepte pas `--family glimmer` —
pin par édition de `state.json`. Aucun `use`/`update`/`remove` sans go explicite ; tout
téléchargement d'engine aussi. Ne jamais écraser un build existant : dossier séparé, l'ancien reste
en rollback. Intégrité : manifest `engine-component.json` du dir (procédure `F:\Models\BUILD-STRATA.md`
§ « Déploiement d'un build local »). Commit Terminal ≠ commit engine.

### Actif — shape q4_lite (Qwen4) : `0.1.94-windows-x86_64-hip-local-q4lite-b8af74553`

- Build `b8af74553` = tip de `local/fractal-qwen4` après fast-forward du 2026-12-30 (base `be44d0c60` + 24 commits
  `dev/long-run-2` : patchs P15-P52 retenus + bancs ; package mesuré `_dl\builds\strata-long-run-2`).
  Déployé le 2026-12-30 (go explicite) : dir copié du pin `be44d0c60` + strata.exe du package mesuré ;
  DLLs/vision/device SHA-identiques ; manifest `engine-component.json` mis à jour, `ec.verify(full=True)` OK.
  **Pas de rebuild** : le fast-forward fait de `local/fractal-qwen4` la source exacte de l'artefact mesuré.
- Activation : config `Strata-configs\qwen4-256k.json` (22 envs + user_args `--short-read 256
  --lookup-max-t 8 --pipeline-windows 2`, liste et rôles : §A ci-dessus) + patch serveur P22 appliqué
  sur Control 0.1.94 (`components\control\0.1.94\serve`, backup `server.py.bak-avant-p22`).
- Validation : smoke commande prod port 18184 + mesure standard 3/3 runs valides (2026-12-30) — perfs en §A.
- **Rollback immédiat** = repinner `be44d0c60` (ci-dessous) + restaurer la config (backup
  `Strata-configs/qwen4-256k.json.bak-20261230-175934` ou historique git) + retirer le patch P22.

### Rollback — q4_lite

- `be44d0c60` (**rollback immédiat** depuis le 2026-12-30, pin du 2026-12-29, combo P1-P14) : dir intact —
  remettre `engine.pinned` à son nom dans `state.json` + restaurer `Strata-configs/qwen4-256k.json`
  (backup `.bak-20261230-175934` ou historique git) + retirer le patch serveur P22.
- `c10c13c15` (rollback de second niveau, pin du 2026-12-28, fork `5bb4c246` = source prod + C10/C13) :
  dir intact — repinner + restaurer la config depuis l'historique git.
- build « def0 » du 2026-12-25 = **build from-source 0.1.94 du tag `v0.2.42` (commit `64056e7d7`)**, déployé
  via commit `ad09d10` ; dir AppData `0.1.94-windows-x86_64-hip-local-q4lite` intact. Le pack
  `Strata-builds\qwen4-0.1.94-gfx1032-def0\` a été **supprimé le 2026-12-31** : aucune config ne le
  référençait (prod = `component:strata-q4-lite`, résolu via le pin AppData).
- `0.1.85-windows-x86_64-hip-rdna2` (source `54bab029f2d7` = tag v0.2.35) reste installé ;
  0.1.87 (tag v0.2.36) = alternative de rollback documentée, bit-exact vs pin (+4-6 % prefill).

### Actif — shape glimmer (Muse) : `0.1.94-windows-x86_64-hip-local-glimmer`

- Build from-source 0.1.94 du moteur standalone `strata-glimmer` (même commit `64056e7d7`, gfx1032),
  pinné le 2026-12-25 soir par édition de `state.json`, **aucun patch local** — parité bit-exacte vs
  binaire signé (A/B greedy 128 tokens). Le signé reste installé en rollback.
  Pack : `Strata-builds\glimmer-1.5-0.1.94-64056e7d\` (README du pack).
- Muse n'est plus servie par Strata en prod depuis le 2026-12-27 (llama.cpp via llama-swap, arbitrage
  utilisateur) ; la config fallback `Strata-configs\muse-48k.json` et le pack tokenizer
  `Strata-builds\glimmer-gsq-rco-iq3_xxs\` ont été **supprimés le 2026-12-31** (inutilisés).
  Profil Muse actuel : `Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF\docs\PROFIL-LLAMA.md`.

### Emplacements disque (racine `…\AppData\Local\Strata\`)

- `components\engine\0.1.84-windows-x86_64-hip-rdna2\` (engine de base release 0.2.34, commit
  `debef41f5c88` — ne fait PAS tourner Qwen4) ; `components\shapes\q4_lite\engine\` (0.1.85-rdna2,
  0.1.93, 0.1.94 signés, def0, c10c13c15, be44d0c60, **b8af74553** présents ; 0.1.89 retiré après
  l'incident du 2026-12-22) ; Terminal (Control) **0.2.42** depuis le 2026-12-25, tourne depuis
  `components\control\0.1.94\`, ancien dans `terminal\0.1.85\`, backup
  `F:\Models\_dl\strata-control-backup-2026-12-25\` (l'engine 0.1.85 correspond au source `54bab029f2d7`).
- Repo source `F:\Models\Strata` (submodule du repo parent, ne tourne jamais directement) :
  branche `local/fractal-qwen4` = cette branche ; `local/fractal-nemochonk-nano` = fork NemoChonk (voir son README) ;
  `local/fractal-glimmer-1.5` @ `64056e7d7` = pin source du build glimmer (aucun patch local) ;
  `local/p350-qwen4` = branche Qwen4 de la machine p350 ; `port-qwen4-0.1.94` sur `64056e7d7` = tag v0.2.42 ;
  `dev/long-run`, `dev/long-run-2` (fusionnée dans `local/fractal-qwen4` le 2026-12-30), `dev/nemochonk-dual` (dev nemochonk,
  fusionnée dans `local/fractal-nemochonk-nano`), `benchmark/rx6600-qwen4-20261221` (`f02f1e83`),
  `archive/qwen4-experiments-2026-12-28` conservées.

### Builds connus (historique des versions testées)

| Build | Provenance | Statut |
|---|---|---|
| 0.1.85-rdna2 (q4_lite) | source `54bab029f2d7` (tag v0.2.35) | **rollback** (ère pin) — baseline historique ; déterminisme spec intermittent |
| 0.1.87 (q4_lite) | tag `v0.2.36` | bit-exact vs pin (nospec et spec, mesuré 2026-12-25) — **alternative de rollback** (+4-6 % prefill) ; clamp WDDM #10420 NemoChonk-only |
| 0.1.89 (q4_lite) | BUILD.json sans changelog exploitable | écarté : incident 2026-12-22 (baseline 51 → 36 tok/s, update auto) ; retiré du disque |
| 0.1.93 (q4_lite) | BUILD.json identique à 0.1.89 hors version | testé 2026-12-25 : parité KO pos 28, déterministe — écarté ; présent sur disque |
| 0.1.94 q4_lite (signé) | prebuilt, feed signé seq 168 | parité KO vs pin (pos 20) en l'état ; réhabilité en config def0 puis remplacé |
| 0.1.94 générique (`components\engine`) | prebuilt, même feed | in use famille « Qwen and other models » ; refuse Qwen4 au chargement (géométrie experts) |
| 0.1.94 q4_lite from-source « def0 » | tag `v0.2.42` = `64056e7d7`, TheRock local | validé bit-exact vs signé (511/511) ; déployé 2026-12-25 (commit `ad09d10`), remplacé comme pin actif le 2026-12-28 par `c10c13c15` ; pack supprimé 2026-12-31 |
| 0.1.94 q4_lite fork `c10c13c15` | commit `5bb4c246` (source prod + C10/C13) | pin actif du 2026-12-28 au 2026-12-29 → rollback de second niveau (dir intact) |
| 0.1.94 glimmer from-source | tag `v0.2.42` = `64056e7d7`, moteur standalone | parité bit-exacte vs signé ; **pin actif shape glimmer** |
| `be44d0c60` (ex-dev/long-run) | `local/fractal-qwen4` `7016f3425` + patchs P1/P3/P5/P6/P12/P13 + fix topo ; tip de `local/fractal-qwen4` du 2026-12-29 au 2026-12-30 | pin actif du 2026-12-29 au 2026-12-30 → **rollback immédiat** (dir intact) — combo mesuré +13,5 % (V1-V4), +24,4 % en config finale (série FIN) |
| `b8af74553` (dev/long-run-2) | tip de `dev/long-run-2` : base `be44d0c60` + patchs P15-P52 retenus + bancs ; package mesuré `_dl\builds\strata-long-run-2` | **pin actif depuis le 2026-12-30** (profil 19 pistes + trio session + P37/P40 + patch serveur P22, arbitrages utilisateur) — déployé (fast-forward `local/fractal-qwen4` + dir + pin + config + smoke + mesure standard OK) |
| 0.1.99 ncx `2004f25bc` (nemochonk) | upstream/main `03bfd7fa6` + patchs cap WDDM, codecs IQ, scratch peer ; branche `local/fractal-nemochonk-nano` | **actif nemochonk** (pack dédié) — voir le README de la branche `local/fractal-nemochonk-nano` ; point ouvert qualité 0.1.99/gfx1032 |

### Packs déployés (`F:\Models\Strata-builds\` — binaires gitignorés, README/BUILD.json trackés)

- `qwen4-35b-a3b-gsq-rco-iq3_xxs\` : pack **runtime** Qwen4 (ce que le moteur charge au runtime via
  `--pack`) — prod Qwen4.
- `glimmer-1.5-0.1.94-64056e7d\` : build from-source du moteur standalone `strata-glimmer` (pin shape glimmer).
- `nemochonk-nano-0.1.99-2004f25bc\` : runtime ncx NemoChonk — prod (config `Strata-configs\nemochonk-8k.json`) ; état et doc sur la branche
  `local/fractal-nemochonk-nano` (README de cette branche).
- Supprimés le 2026-12-31 : pack engine « def0 » `qwen4-0.1.94-gfx1032-def0\` (aucune config ne le
  référençait ; build = commit `64056e7d7`, déploiement `ad09d10`) et pack tokenizer
  `glimmer-gsq-rco-iq3_xxs\` (avec la config fallback `muse-48k.json`, inutilisée depuis le 2026-12-27).

### Validation des builds from-source

- engine 0.1.94 q4_lite compilée depuis le tag `v0.2.42` : **bit-exacte vs le binaire officiel 0.1.94
  installé** (parité top-1 511/511 positions, delta logprob 0,0 ; perf dans le bruit — détail :
  `Qwen4-35B-A3B-GSQ-RCO-GGUF\docs\MESURES-STRATA.md` § « Validation du build from-source »).
  Harnais : `_dl\strata-engine-tests\run_strata_custom094.py`, séquence A→B×2→A solo XT, pin de prod intact.
- engine 0.1.94 glimmer (moteur standalone) : **parité bit-exacte vs le signé** (greedy 128 tokens).
- engine 0.1.99 ncx nemochonk (commit `41b5dabe3`) : validation **fonctionnelle** dual 2 cartes
  (load + génération HTTP, cap appliqué) — voir README `local/fractal-nemochonk-nano` ; **parité numérique
  vs 0.1.94 non établie → point ouvert bloquant** (sortie dégénérée sur gfx1032, aussi en mono).
- Le non-déterminisme run-to-run de 0.1.94 est une propriété de la version, pas un défaut du build
  (B-m2/A-final divergent entre eux).

## D. Verdicts moteur+machine (fractal) — ne pas retester sans justification nouvelle

Condensé des verdicts engine+machine valables quel que soit le modèle servi par Strata sur cette
machine (toutes branches : `local/fractal-qwen4`, `local/fractal-nemochonk-nano`, `local/fractal-glimmer-1.5`). Sources complètes (preuves,
mesures, renvois) : subsection « Moteur+machine — à reporter » de
`Qwen4-35B-A3B-GSQ-RCO-GGUF/docs/PISTES-ECARTEES.md` (repo F:\Models).

- **`STRATA_WIN_HIP_RISKY=1`** : ne pas tenter — débloque `--adapt-async`/`STRATA_ADAPT_OVERLAP`
  refusés sur Windows HIP au prix d'un précédent GPU fault gfx1030 + reset pilote (event 4101).
- **Réserve VRAM < 640 MiB** (`--vram-reserve-mib 512/320`, `STRATA_WDDM_VRAM_FLOOR=0`) : ne pas
  tester — 640 MiB = plancher de sécurité WDDM du moteur (`low_vram_rules.hpp`), en dessous
  Windows page la mémoire GPU vers la RAM.
- **RDNA23 sur gfx1032** : pas de build — les gardes (`rdna23_opt.hpp`, `q4_rdna23.cu`) n'acceptent
  que gfx1100 42/84 CU ou gfx1031 20/40 CU ; nos gfx1032 28/32 CU 8 Go échouent sur tous les critères.
- **Voies structurellement mortes** : `FNX_*` (SPLIT_ENGINE Linux/NVIDIA), `STRATA_KVA=1` (mono-GPU),
  `STRATA_DMA_BATCH` (CUDA 13+), `VRAM_ELASTIC`/`SPLIT_ENGINE` (NVIDIA/Linux), `--kv-grow` (refusé
  en multi-GPU), `STRATA_SPLIT_CHUNK16K=1` (gfx12), helper caches (CUDA 2 cartes),
  `STRATA_PRIMARY_DEVICE` (layer split refusé avec), `STRATA_STAGER_*` (calibré blobs SSD, arène
  RAM pinnée chez nous).
- **Sampling GPU du draft MTP en dual gfx1032** (C5) : pas de chemin de sampling GPU du draft sur
  notre setup dual (gates matériels) — analyse source, écarté sans campagne.
- **Paths tunés gatés off HIP par politique** (Suite 2) : tri source exhaustif — aucun applicable à
  notre config (mono-requête, types IQ, gfx1032, spec K=3) : tq_sub8/tq_stage (trellis), GR_V70
  (Volta), rdna_gr (gfx11+), fuse_hits/zero_copy_combine (dec_batch), one_token_self_commit (T==1),
  gu_nt512 (types K-quants/Q8_0), gates `#if !HIPCC`.
- **`STRATA_GRAPH_PRIO=1`** : mort sur build HIP — `graph_prio_on()` (verify.cpp:391-407) retourne
  false dès que `STRATA_USE_HIP` est défini ; priorité de streams dans les graphes capturés =
  CUDA/NVIDIA only.
- **`--dump-routing` / `STRATA_L3_PF`** : chemin one-shot mono-GPU uniquement, inutilisable en serve.
- **Défauts du setup Strata** (audit groupé 2026-12-28) : clos, aucune candidate actionnable —
  réserves VRAM/WDDM, PIN=2/reserve256, keep-free 4, KV/prefill/spec et presets déjà clos, adoptés
  ou imposés ; `ARENA_RAM_WAIT_S=90` ne concerne que le gate de lancement ; `ROCBLAS_VERBOSE=1` ne
  journalise qu'à l'initialisation.
- **`STRATA_FUSE_CONVAB=1`** : forceable sur HIP mais mesure amont −0,3 % (gfx1201) → écarté sans
  justification nouvelle (règle config-gated).
- **A4 PCIe share / A5 `STRATA_ADAPT_LAG=2`** : PcieAuto déjà actif sur gfx103x discret
  (`pcie_share_rule.hpp:48`, misses ~0,3 %) ; swaps d'experts rares (cache ~99,7 % de la masse
  routée) → effets probables sous le bruit. `STRATA_PCIE_FAST_LINK=1` N/A en PCIe gen3.
