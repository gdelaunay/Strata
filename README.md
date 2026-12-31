# Strata — fork `local/opti-nemochonk` (NemoChonk / Mistral 5 Nano Preview)

Fork local de [Strata](https://github.com/Niko1221/Strata) — branche `local/opti-nemochonk`,
poussée sur origin (fork `gdelaunay/Strata`) avec go Goulwen — **jamais vers upstream**
(Niko1221/Strata ; remote `upstream` en push DISABLED). Base : upstream/main `03bfd7fa6`
(v0.2.47, engine 0.1.99, HIP). But : faire tourner NemoChonk-Nano-95B-A7B en **dual 2× GPU**
sur le setup ci-dessous. Patchs locaux **opt-in** : le cap ne s'applique que si le peer est
actif, défauts upstream préservés sinon.

## Setup cible

- **CPU / RAM** : i7-10700K · 32 Go DDR4-2400
- **GPU** : 2× AMD RDNA2 **gfx1032** — RX 6600 8 Go (device HIP 0, écrans branchés) + RX 6600 XT 8 Go (device HIP 1)
- **OS** : Windows, WDDM (driver 32.0.21045.35002) · stockage NVMe
- **Modèle servi** : NemoChonk-Nano-95B-A7B-Preview GSQ-RCO **IQ2_XXS** (28,1 Go, 2,25 bpw,
  experts 22,54 GiB), arch `nemochonk`, runtime **ncx** (`strata-nemochonk.exe`, cible CMake `ncx`).

## A. Usage — profil de launch (config `strata-configs\nemochonk-8k.json`, port 18185)

Launch : `…\AppData\Local\Strata\terminal\current\python\python.exe …\terminal\current\strata.py serve --profile F:\Models\strata-configs\nemochonk-8k.json --port 18185`
(même pattern que la prod Qwen4 ; HTTP/template/tokenizer côté terminal).

- **Exe** : pack `F:\Models\strata-packs\nemochonk-0.1.99-gfx1032-41b5dabe3\strata-nemochonk.exe` (chemin direct).
- **Args** : `--model <gguf IQ2_XXS> --ctx 8192 --peer-device 1 --peer-pool` ; env `HIP_VISIBLE_DEVICES="0,1"`.
- **Tokenizer** : clé `tokenizer` obligatoire → `<dossier modèle>\tokenizer-serve` (généré au 1er start
  depuis `tekken.json` posé à côté du GGUF, sha256 pinné dans `nemochonk_family`).
- **Empreinte mesurée** (ctx 8192, dual) : ~8 Go VRAM GPU0 + 6,4 Go VRAM GPU1 (peer pool) + 6 Go RAM
  pinnée + ~6,6-7,2 Go RAM pageable + buffers → **prévoir ~15 Go de RAM libre au launch**.

**Perfs de référence** (smoke 2026-12-31, build `41b5dabe3`, dual, prompt 8 tok temp 0 — pas une
campagne) : décodé **~15,4 tok/s** (`DONE 32 8 676.85 2083.47`), load ~35-40 s, cap appliqué
(18,57 → 6,00 GiB). Mesures standard à conduire selon
`Qwen4-35B-A3B-GSQ-RCO-GGUF/docs/PROTOCOLE-MESURES.md` (harnais adapté :
`NemoChonk-Nano-95B-A7B-GSQ-RCO-GGUF/docs/runs-strata/2026-12-31-nemochonk-mesure-standard-dual/`).

## B. Contenu du fork

1 commit au-dessus de `03bfd7fa6` :

- **`41b5dabe3` — cap du tier RAM pinné à 6 GiB quand le peer est actif** (`ncx_main.cu`,
  `Engine::setup_experts()`, +16 lignes). Pourquoi : sous WDDM multi-adaptateurs, les pages
  pinnées sont comptées/mappées **par adaptateur dont le contexte est initialisé** ; au-delà
  d'un plafond cumulé (~16-18 GiB sur une machine 32 Go), le mapping DMA du 2e adaptateur échoue
  silencieusement → `unspecified launch failure` (719) au premier H2D du peer. Mesuré sur
  2× RX 6600 8 Go (32 Go RAM), engine 0.1.99 : **dual OK jusqu'à 7 GiB pinnés, échec à 8 GiB** ;
  mono inchangé. Le cap (6 GiB, marge sous le seuil) ne s'applique que si le peer est actif,
  couvre `--ram-gib` auto et explicite, débordement → RAM pageable, override env
  `NCX_PEER_PIN_CAP_GIB`. Validé : dual load+génération sur 2 cartes en config défaut, contrôle
  mono inchangé. Détail mesures : `NemoChonk-Nano-95B-A7B-GSQ-RCO-GGUF/docs/MESURES-STRATA.md`.

## C. Builds, pack déployé et rollback (état machine, 2026-12-31)

- **Actif** : pack `F:\Models\strata-packs\nemochonk-0.1.99-gfx1032-41b5dabe3\` — `strata-nemochonk.exe`
  (sha256 `e669bff216e78e27a210300828e468c7e6fcb44d4e62de2e199e3e983d482b1f`) + DLLs HIP/ROCm
  (copiées de `C:\TheRock\build\bin`, même toolchain) + CRT MSVC + `BUILD.json` + README du pack.
- **Build** : from-source du commit `41b5dabe3` — worktree détaché `F:\Models\_dl\strata-41b5dabe3\`,
  recette `F:\Models\_dl\builds\strata-41b5dabe3-nemochonk-hip-gfx1032\run-fix.cmd`
  (`NC_HIP_ARCH=gfx1032`, TheRock `C:\TheRock\build`, clang 24 ; recette générale :
  `F:\Models\BUILD-STRATA.md` § « Recette engine nemochonk »).
- **Rollback immédiat** : restaurer `strata-configs\nemochonk-8k.json.bak-20261231-mono-094`
  (mono engine 0.1.94 sur XT, build `_dl\builds\strata-0d412b5e9-nemochonk-hip-gfx1032\`).
- Build candidat 0.1.99 **sans patch** : `_dl\builds\strata-03bfd7fa-nemochonk-hip-gfx1032\`
  (diagnostic ; le dual y crash au-delà de 7 GiB pinnés — ne pas servir en l'état).
- Règle : ne jamais écraser un build existant, dossier séparé, l'ancien reste en rollback ;
  chaque build déployé correspond à un commit de cette branche.

## D. Point ouvert bloquant (2026-12-31)

La **qualité de sortie de l'engine 0.1.99 sur gfx1032 est dégénérée** : sortie en boucle
(« <unk> fu fu… », finish=length) y compris **en mono** et à temp 0, alors que l'engine 0.1.94
donnait du texte correct sur le même prompt → **régression numérique 0.1.94 → 0.1.99 sur
gfx1032, indépendante du dual et du cap**. Conséquence : les mesures de perf tant que la sortie
boucle sont trompeuses (cache experts ~86 % de hit sur contenu répétitif → décodé gonflé).
Chantier « parité / numéricité 0.1.99 gfx1032 » à mener **avant** les mesures standard.
Piste notable : la ligne ARCH applique une table de tuning « RX 6700 XT gfx1031 » à du gfx1032.
