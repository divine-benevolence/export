---
title: The Periodic Table of Export
dek: Sixty-seven things that you meet between a PyTorch model and a chip. Columns follow the way down, colours say what kind of thing it is.
wide: true
bodyclass: no-terms
ten: |
  When you move house there are boxes, a lift, a van, a list, a man with a trolley. At first you see only chaos. Then you notice that each thing belongs to a moment: packing, carrying, driving, unpacking.

  This table sorts the things for moving a model in the same way. Read it from left to right, and you have made the whole trip once.
try: "Write each step of brushing your teeth on a slip of paper, and each thing you need on another in a different colour. Lay them out so that somebody could follow. What is a row, what is a column?"
src: [pt-export, onnx-spec, et-docs, digits-data]
---
<div class="pt wide" id="ptable"><noscript>The table needs JavaScript. The same things are explained in the chapters.</noscript></div>
{% include table_data.html %}

## How to read it

The first three columns are about getting a graph at all. The middle ones change it. From *Files* on it leaves the workshop. Where a tile has a code box, the example was run on PyTorch 2.16.0 with the digit net of this guide, and the dark box shows what it printed.
