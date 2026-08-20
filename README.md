# pdfx

PDF triage & extraction for agents. Classify the document first, extract to
files, render what cannot be extracted, then look at it.

```sh
pdfx auto <pdf>                    # text + tables + page renders + images
pdfx find <pdf> '<regex>' -C 2     # aim at a value instead of dumping the file
pdfx probe <pdf>                   # what kind of pages are these? what will fail?
pdfx selftest                      # verify the heuristics still hold
```

## Why this exists

Naive PDF handling burns a context window and produces confident nonsense.
`pdfx` encodes a specific strategy:

1. **Classify before extracting.** A born-digital text PDF, a scanned bitmap,
   and a vector drawing (schematic/chart) need three different pipelines.
   Running text extraction on a scan yields `""` and the wrong conclusion
   ("the PDF is empty"). `probe` decides which pipeline applies, per page.

2. **Never dump content to stdout.** Every command writes artifacts to a
   workdir and prints only a bounded summary plus explicit next steps. Use
   `find` to aim at the few lines that matter instead of reading a 300-page
   dump.

3. **Extract vs. render are different problems.** Raster XObjects embedded in
   the file can be *extracted* losslessly. Vector artwork (a schematic, a
   plot) has no image file to extract at all and must be *rendered*.
   Conflating the two is why tools report "this PDF has no images" about a
   page full of diagrams.

4. **Look at the pixels.** `sheet` + `serve` turn extracted/rendered PNGs into
   a single localhost URL, so a screenshot (human or automated) sees the
   actual pixels instead of a text dump.

5. **Cross-verify.** `find` exists so a value read off a picture can be
   checked against the text layer. Agreement between two independent paths is
   the only cheap defence against hallucinated numbers.

## Install

```sh
pipx install git+https://github.com/mainsoft2024/pdfx.git
# or
pip install git+https://github.com/mainsoft2024/pdfx.git
```

From a local clone:

```sh
git clone https://github.com/mainsoft2024/pdfx.git
cd pdfx
pip install -e .
```

This installs a `pdfx` command on your `PATH`.

### Dependencies

- **PyMuPDF** — required (installed automatically).
- **pdfplumber** — optional, needed only by `pdfx tables`. Install with
  `pip install "pdfx-cli[tables]"` or just `pip install pdfplumber`.
- **Pillow** — optional, needed only by `pdfx selftest`.

No system binaries required — poppler and tesseract are **not** needed.

## Commands

```
pdfx probe   doc.pdf                        classify pages: text / scanned / vector / image
pdfx text    doc.pdf                        extract the text layer to a file
pdfx find    doc.pdf 'V(DD|CC)' -C 2         regex search extracted text (page+line+context)
pdfx tables  doc.pdf                         extract ruled tables to CSV (needs pdfplumber)
pdfx images  doc.pdf                         extract embedded raster images
pdfx render  doc.pdf --pages 4-6 --dpi 200   rasterise pages to PNG
pdfx crop    doc.pdf --page 5 --rect 0,0,50,40 --dpi 400   high-DPI zoom on part of a page
pdfx sheet   doc.pdf                         build one HTML contact sheet of the PNGs
pdfx serve   doc.pdf --daemon                serve the workdir on localhost
pdfx auto    doc.pdf                         probe, then run the pipelines this PDF needs
pdfx selftest                                verify the heuristics against a generated fixture
```

Add `--json` to any command for machine-readable output.

## Output

Everything lands in `.pdfx/<pdf-stem>/` **relative to the current directory**
(`text/`, `tables/`, `pages/`, `images/`, `sheet.html`, `manifest.json`). It is
regenerable and safe to `.gitignore` — never commit it.

## What it does that general PDF tools do not

Almost everything here overlaps with existing tools, and deliberately so:
text, render, crop and tables are thin orchestration over PyMuPDF and
pdfplumber. If you only need page text, `pdftotext -layout` is a fine answer.

Exactly one behaviour is not available elsewhere. Measured on a real
Word-produced datasheet, against `pdftotext -layout`, `pdftotext -raw`,
`mutool draw -F txt`, PyMuPDF (sorted and raw), pymupdf4llm, pdfplumber,
pdfminer.six and pypdfium2 — **all eight return `60s` where the spec means
`60µs`**, and the timing table's unit column reads `s` for `µs`. Wrong by
10⁶, and it still looks like a sane spec.

They are not buggy. The PDF's own ToUnicode CMap says `<0050> <F06D>` — Word
emitted the Symbol run using Microsoft's private-use convention, so every
extractor is faithfully reporting what the file declares. The information
needed to undo it is out of band: the base font is `/Symbol`, and Symbol's
encoding is fixed by the PDF spec. `pdfx` applies that table and reports how
many glyphs it repaired, so the correction is visible rather than silent.

The repair is scoped by font evidence, which matters more than the repair
itself. Wingdings, Webdings and the Korean HY/HCR dingbat fonts use the same
U+F0xx block with unrelated meanings — Wingdings U+F06E is a bullet square,
not Greek nu. Across a sample of real-world PDFs, Symbol damage appeared in a
small minority of files and non-Symbol PUA usage in others, so repairing by
codepoint alone corrupts more documents than it fixes. `repair_pua()`
therefore requires an allow-set built from the page's own spans, and a
codepoint claimed by both a Symbol and a dingbat run is left alone. Glyphs
outside the Symbol table are never guessed.

Reading order is *not* a differentiator: unsorted PyMuPDF, pymupdf4llm and
pypdfium2 already order multi-column text correctly. `pdfx` matches them.

A page whose content is artwork (schematics, PCB layouts) has no text to
extract at all — `probe` flags it, and you have to look at the render.

## License

MIT — see [LICENSE](LICENSE).
