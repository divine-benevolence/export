# CLAUDE.md: Export

Instructions for any assistant (or person) editing this repository.

## Standing rules from the owner

1. **The last page is always the references page.** `sources.md` stays the final entry of `_data/nav.yml`. It is
   generated from `_data/sources.yml`; add a source there and its id to the `src` list of the page that uses it.
2. **The appearance selector is a paint-palette icon, icon only.** Never a label, never "Aa".
3. **Content comes first.** Every chapter has at least one figure and one live lab, "In short", "Check yourself", a summary
   for a ten-year-old with something to try, links to the other guides, and its sources. All of this is front matter.
4. **Nothing appears out of nowhere.** The Big Picture comes first. New terms go in `_data/glossary.yml`.
5. **Numbers are honest.** A number was printed by an example that ran, recorded from a real run, computed in the lab, or cited.
   A lab that simplifies or assumes says so.
6. **Plain words.** Short sentences, no hype, no emoji, no small capital labels over headings.

## Build and check

```bash
bundle exec jekyll build --baseurl /export       # LC_ALL=C.UTF-8
python3 tools/build_labs.py                                   # labs.md lists every lab
python3 tools/check_site.py                                   # structure, ids, links, sources-last, palette icon
python3 tools/run_snippets.py --check                         # needs torch, executorch, onnx, onnxruntime, litert-torch, coremltools, openvino, torch-mlir
python3 tools/run_elements.py --check                         # the examples of the periodic table
node tools/shoot.js http://localhost:4000/export # render every page at two widths (Playwright)
```

`run_snippets.py` runs a `python` or `bash` block that is followed at once by a `text` block. Without `--check` it writes the
output into the page. Blocks that start with `# timed` run alone, and only the pattern of their output is compared.

## Layout

- One idea carries the guide: a model leaves Python step by step, and each step gives up something in exchange.
- `tools/make_data.py` measures sizes and runtimes on a processor and writes `assets/js/data.js`. What needs a phone or a GPU was not run, and the page says so.
- Identity: a mail-order catalogue in bottle green and brass.
- 18 chapters and two appendices; numbers and order are in `_data/nav.yml`, words in `_data/glossary.yml`, the periodic table in
  `_data/elements.yml` (outputs in `elements_out.json`).
- `assets/js/figs.js`: figures (`data-fig`). `labs.js`: labs (`data-lab`). `bigpic.js`: the sixteen panels. `data.js`: recorded numbers.
- `assets/js/{viz,more,kit}.js` and `assets/css/{kit,more}.css` are shared by JAX Essentials, Export, Security, Computational
  Photography and Hugging Face: change them everywhere at once. `site.css` is this guide's identity.

## The film

- `video.md` with `_data/video.json` (scenes, captions) and `assets/video/`. The film has a script of its own and does not repeat the
  Big Picture. `tools/film/` holds the script and the Blender scenes; how to render it is at the top of `tools/film/make.py`.

## Footer bar and search tags

- `assets/js/footbar.js` adds Star, Bookmark, Share, Cite and the visitor count after the feedback link. The file is the same
  in every guide: change it everywhere at once.
- `_includes/seo.html` writes the canonical address, preview card and citation tags. The preview picture is
  `assets/social.png` (1200 × 630, a screenshot of the home page): retake it after a redesign.

## Step-by-step walkthroughs

- `<details class="walk" id="walk-ID" data-walk="PACK/ID"><summary>Title</summary></details>` on one line, with a blank line on both sides. It is always
  closed at first. Opened, it lists every step with its formula and variables, then runs the same steps on real tensors: each formula is
  drawn with the tensors in the places of their names, and large tensors as a stack of channels.
- `assets/js/walk.js` is the engine and explains the format at the top; `assets/css/walk.css` its look. Packs here: `walk-calib.js`, `walk-lm.js`, `walk-net.js`.
  Engine, style, packs and `tools/test_walks.js` are the same files in every guide: change them everywhere at once.
- `node tools/test_walks.js` runs every walkthrough with every setting. Numbers are computed in the page, never typed.

## Languages

- The chapters are written in English only. `assets/js/i18n.js` shows them in Chinese, block by block, from the generated dictionaries in
  `i18n/zh/`. It is the same file in every guide: change it everywhere at once. Never edit a dictionary by hand.
- After an edit the changed paragraph shows in English until the dictionaries are made again. How:
  `scripts/guides-i18n/README.md` in `divine-benevolence.github.io`.
- `translate="no"` on an element keeps it, and all inside it, in English.
