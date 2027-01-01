# Strata — fork `local/fractal-nemochonk-nano` (NemoChonk / Mistral 5 Nano Preview)

Fork local de [Strata](https://github.com/Niko1221/Strata) — branche `local/fractal-nemochonk-nano`,
poussée sur origin (fork `gdelaunay/Strata`) avec go explicite — **jamais vers upstream**
(Niko1221/Strata ; remote `upstream` en push DISABLED). Base : upstream/main `03bfd7fa6`
(v0.2.47, engine 0.1.99, HIP). But : faire tourner NemoChonk-Nano-95B-A7B en **dual 2× GPU**
sur le setup ci-dessous. Patchs locaux **opt-in** : ils ne s'appliquent que si le peer est
actif, défauts upstream préservés sinon.

## Setup cible

- **CPU / RAM** : i7-10700K · 32 Go DDR4-2400
- **GPU** : 2× AMD RDNA2 **gfx1032** — RX 6600 8 Go (device HIP 0) + RX 6600 XT 8 Go (device HIP 1)
- **OS** : Windows, WDDM · stockage NVMe
- **Modèle servi** : NemoChonk-Nano-95B-A7B-Preview GSQ-RCO **IQ2_XXS** (28,1 Go, 2,25 bpw,
  experts 22,54 GiB, **quants mixtes par couche** : IQ2_XXS/IQ2_XS/IQ3_S/IQ3_XXS/IQ4_NL/I8),
  arch `nemochonk`, runtime **ncx** (`strata-nemochonk.exe`, cible CMake `ncx`).

## A. Usage — profil de launch (config `Strata-configs\nemochonk-8k.json`, port 18185)

Launch : `…\AppData\Local\Strata\terminal\current\python\python.exe …\terminal\current\strata.py serve --profile F:\Models\Strata-configs\nemochonk-8k.json --port 18185`
(même pattern que la prod Qwen4 ; HTTP/template/tokenizer côté terminal).

- **Exe** : pack `F:\Models\Strata-builds\nemochonk-nano-0.1.99-2004f25bc\strata-nemochonk.exe` (chemin direct).
- **Args** : `--model <gguf IQ2_XXS> --ctx 8192 --peer-device 1 --peer-pool` ; env `HIP_VISIBLE_DEVICES="0,1"`.
- **Tokenizer** : clé `tokenizer` obligatoire → `<dossier modèle>\tokenizer-serve` (généré au 1er start
  depuis `tekken.json` posé à côté du GGUF, sha256 pinné dans `nemochonk_family`).
- **Empreinte mesurée** (ctx 8192, dual) : ~8 Go VRAM GPU0 + 6,4 Go VRAM GPU1 (peer pool) + 6 Go RAM
  pinnée + ~7-10 Go RAM pageable + buffers → **prévoir ~15 Go de RAM libre au launch**.

**Perfs de référence** (build `2004f25bc`, dual, temp 0 effort low) :
- **Campagne standard 3 runs process frais** (2026-12-31 nuit, « standard nemochonk v1 » : prompt-long
  tronqué 20 000 car. ≈ 5245 tok car ctx 8192, max_tokens 2000) : **3/3 runs valides** — prefill
  **médiane 34,6 tok/s** (34,1-34,8), décodé **médiane 27,1 tok/s** (26,6-27,3), finish stop,
  cache experts ~56 % de hit. Artefacts :
  `NemoChonk-Nano-95B-A7B-GSQ-RCO-GGUF/docs/runs-strata/2026-12-31-nemochonk-mesure-standard-dual/`.
- Smokes : prompt court (23 tok) → décodé 24-27,5 tok/s ; prompt long 5245 tok → prefill ~33 tok/s
  à froid (process frais), ~165 tok/s à pool chaud (après une première requête), load ~35 s.

## B. Contenu du fork

3 commits de patch au-dessus de `03bfd7fa6` (+ commits de docs README) :

- **`41b5dabe3` — cap du tier RAM pinné à 6 GiB quand le peer est actif** (`ncx_main.cu`,
  `Engine::setup_experts()`). Pourquoi : sous WDDM multi-adaptateurs, les pages pinnées sont
  comptées/mappées **par adaptateur dont le contexte est initialisé** ; au-delà d'un plafond
  cumulé (~16-18 GiB sur une machine 32 Go), le mapping DMA du 2e adaptateur échoue
  silencieusement → `unspecified launch failure` (719) au premier H2D du peer. Mesuré sur
  2× RX 6600 8 Go (32 Go RAM), engine 0.1.99 : **dual OK jusqu'à 7 GiB pinnés, échec à 8 GiB** ;
  mono inchangé. Le cap (6 GiB, marge sous le seuil) ne s'applique que si le peer est actif,
  couvre `--ram-gib` auto et explicite, débordement → RAM pageable, override env
  `NCX_PEER_PIN_CAP_GIB`.
- **`abdfe3967` — pose les codecs IQ de la couche courante avant le dispatch peer**
  (`ncx_main.cu`, site d'appel, +9 lignes). Pourquoi : les kernels IQ HIP choisissent leur
  chemin de décodage via des globals hôte (`set_gguf_iq_layer_codes`) que `pool_group` pose
  pour GPU0 **après** le dispatch peer, et que le dispatch ne posait jamais. Sur un GGUF à
  quants **mixtes par couche**, GPU1 décodait chaque couche avec les codecs de la couche
  précédente → lignes d'experts garbage → sortie dégénérée (« fu fu… ») dès le 1er token.
  Diagnostic : mono propre (même avec 11,9 Go pageable), dual en boucle ; dual `NCX_HIP_IQ=0`
  propre (les kernels génériques lisent les codecs par expert dans la table de descripteurs) ;
  dual en boucle avec spec off, cap pinné 2 Go ou pool peer réduit à 239 experts. Le fix pose
  les codecs de la couche avant `dispatch` (couvre `run_local`/EP-2 aussi) ; les pointeurs
  colw2 étant des buffers device GPU0, le peer garde `nullptr` (W2 row-major depuis son shard).
  Validé : dual HTTP propre sur 2 prompts, pool peer complet, chemin hipiq actif.
  Détail mesures : `NemoChonk-Nano-95B-A7B-GSQ-RCO-GGUF/docs/MESURES-STRATA.md`.
- **`2004f25bc` — garde le scratch IQ device-local hors du launch peer**
  (`ncx_peer.cu` + `ncx_hip_iq.cuh` + `ncx_kernels.{hpp,cu}`, +15/-6 lignes). Pourquoi :
  le chemin IQ HIP garde du scratch device dans des globals hôte — `g_iq_grp` (Path A
  « grouped prefill », actif seulement à **T ≥ 32**), `g_act_buf` et les pointeurs colw2
  (Path C), alloués par `cudaMalloc` sur le device courant. Le dispatch peer allouait
  `g_iq_grp` sur GPU1 puis GPU0 lisait/réallouait/libérait ces pointeurs cross-device →
  crash dur dans le thread DMA du runtime HIP ~2-3 s après le début d'un prefill long,
  sur les hôtes sans P2P. En dessous de T=32 Path A ne s'active jamais (d'où l'invisibilité
  sur prompts courts). Le fix pose `g_ncx_peer_iq_launch` autour du `launch_expert_pairs`
  du peer (pattern save/restore de `g_probe`) et garde Path A, `g_act_buf` et colw2 dessus ;
  le peer retombe sur le chemin single-pair. Path B (dédup) déjà par device, inchangé.
  Validé : GEN direct 100 et 5245 tokens + HTTP prompt 5245 tokens, tous complets en dual
  sans override d'env (avant : access violation ~2-3 s dans le prefill).

## C. Builds, pack déployé et rollback (état machine, 2026-12-31)

- **Actif** : pack `F:\Models\Strata-builds\nemochonk-nano-0.1.99-2004f25bc\` — `strata-nemochonk.exe`
  (sha256 `550c03e527bce8c2626987c64c7da00a395429c8b2ef4f33b158baf4bd0d429d`) + DLLs HIP/ROCm
  + CRT MSVC + `BUILD.json` + README du pack.
- **Build** : from-source du commit `2004f25bc` — worktree `F:\Models\_dl\strata-41b5dabe3\`
  (branche `dev/nemochonk-peer-iq`), recette
  `F:\Models\_dl\builds\strata-2004f25bc-nemochonk-hip-gfx1032\run-fix.cmd`
  (`NC_HIP_ARCH=gfx1032`, TheRock `C:\TheRock\build`, clang 24, build 41/41 ; recette générale :
  `F:\Models\BUILD-STRATA.md` § « Recette engine nemochonk »).
- **Rollback immédiat** : rebuild from source du commit `abdfe3967` (branche `dev/nemochonk-peer-iq`,
  fix 1+2 — prefill long dual crashant, prompts courts OK) puis repasser l'exe de `Strata-configs\nemochonk-8k.json`
  dessus (backup `nemochonk-8k.json.bak-20261231-dual-abdfe3967`) ; pack binaire supprimé le 2026-12-31.
- **Rollback mono 0.1.94** : restaurer `Strata-configs\nemochonk-8k.json.bak-20261231-mono-094`
  (build `_dl\builds\strata-0d412b5e9-nemochonk-hip-gfx1032\`).
- Build candidat 0.1.99 **sans patch** : `_dl\builds\strata-03bfd7fa-nemochonk-hip-gfx1032\`
  (diagnostic ; le dual y crash au-delà de 7 GiB pinnés — ne pas servir en l'état).
- Règle : ne jamais écraser un build existant, dossier séparé, l'ancien reste en rollback ;
  chaque build déployé correspond à un commit de cette branche.

## D. Points ouverts (2026-12-31)

- **IQ3_XXS testé (2026-12-31 nuit)** : ne tient pas en RAM en dual (experts 30,5 GiB, ~5,6 Go en
  débordement SSD) → décodé 19,4 tok/s vs 27,1 IQ2 (-28 %), prefill identique (33,8 vs 34,6).
  Recommandation : rester sur IQ2_XXS. Détail : MESURES-STRATA du modèle, entrée « test comparatif IQ3 ».
  Ré-ouverture possible si ~31 Go de RAM libre un jour ou arbitrage qualité.
- **Limite connue mono** : prefill long avec le `pp_max=4096` par défaut (HIP) — chemin
  « borrow » pp-pool qui évince des slots à chaud → ULF 719 ; workaround validé
  `NCX_PP_CHUNK=0`. Le dual n'est pas concerné (`pp_begin` retourne `tmax` quand le peer
  est actif). Root cause pas pinchée.
- Piste amont non testée : la ligne ARCH applique une table de tuning « RX 6700 XT gfx1031 »
  à du gfx1032 (valide en mono et en dual après les 3 patchs, mais pas optimisée pour gfx1032).

## E. Verdicts moteur+machine (fractal) — ne pas retester sans justification nouvelle

Copie de la section D du README de la branche `local/fractal-qwen4` — mêmes verdicts, valables pour toutes
les branches Strata de cette machine. Sources complètes : subsection « Moteur+machine — à reporter »
de `Qwen4-35B-A3B-GSQ-RCO-GGUF/docs/PISTES-ECARTEES.md` (repo F:\Models).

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
