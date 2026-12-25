---
title: The Big Picture
dek: One net rides from a Python file to a chip. Fifteen stops, and at each one you see what it looks like there.
wide: true
bodyclass: no-terms
scripts: [/assets/js/bigpic.js]
ten: |
  You have invented a game and want children in another country to play it. First you write down the rules, so that you do not have to be there. Then someone translates them. Then somebody notices that two rules can be put into one. In the end it fits on a card in the box.

  The children who open the box never meet you. But they play your game. That is what happens to a model on its way to your phone.
try: "Explain a game in only six short sentences to someone who does not know it. Which rule did you forget? They will find out."
src: [pt-export, pt-216, mlir-paper, ort-docs, digits-data]
---
<div class="tour wide">
<div class="tour-stage"></div>
<div class="tour-cards">
<section class="stop-card"><h2>A program</h2><p>Four lines of Python and 2,746 numbers. It reads handwritten digits and is right 98.9 percent of the time.</p><p>It works. But it needs Python, PyTorch and several hundred megabytes around it.</p><p class="go-to"><a href="01_why_lower.html">Why lower a model</a></p></section>
<section class="stop-card"><h2>Someone watches</h2><p><strong>torch.export</strong> runs the program with a stand-in for the picture. It has a shape and no contents. Every operation it meets is written down.</p><p class="go-to"><a href="02_capture.html">Capturing a graph</a></p></section>
<section class="stop-card"><h2>Six operations</h2><p>That is all there was. No classes, no Python. The weights are inputs now, with a table that says which is which.</p><p class="go-to"><a href="03_exported_program.html">Reading an exported program</a></p></section>
<section class="stop-card"><h2>Where it stops</h2><p>If the program asks “is this larger than zero?”, the stand-in has no answer. The export fails, and it is right to. You write both ways down, or choose a form that needs no question.</p><p class="go-to"><a href="04_when_it_fails.html">When export fails</a></p></section>
<section class="stop-card"><h2>What may change</h2><p>One picture or sixty-four? If the size is to stay open, you have to say so. Then a <strong>symbol</strong> travels through the graph in its place.</p><p class="go-to"><a href="05_dynamic_shapes.html">Dynamic shapes</a></p></section>
<section class="stop-card"><h2>Smaller words</h2><p>PyTorch knows more than two thousand operators, a chip perhaps forty. Large ones are taken apart until only known ones are left.</p><p class="go-to"><a href="06_decompositions.html">Operators and decompositions</a></p></section>
<section class="stop-card"><h2>A common language</h2><p>Between the frameworks and the chips lie a few small, exact languages. Whoever speaks one of them is connected to everybody else.</p><p class="go-to"><a href="07_mlir.html">MLIR and StableHLO</a></p></section>
<section class="stop-card"><h2>Tidy up</h2><p>The normalization disappears into the convolution, the ReLU too. The same answers from fewer steps.</p><p class="go-to"><a href="08_graph_passes.html">Rewriting the graph</a></p></section>
<section class="stop-card"><h2>Shorter numbers</h2><p>32 bits become 8, with a scale that says how large one step is. The graph notes where, and the runtime makes integer arithmetic out of it, if it knows how.</p><p class="go-to"><a href="09_quantized_graphs.html">Quantized graphs</a></p></section>
<section class="stop-card"><h2>Every result has a place</h2><p>All sizes are known, so the memory can be divided beforehand. Results that never meet share the same space.</p><p class="go-to"><a href="10_memory.html">Memory and layout</a></p></section>
<section class="stop-card"><h2>The ground floor</h2><p>Loops, and in them instructions that treat eight numbers at once. This is what the processor really does.</p><p class="go-to"><a href="11_codegen.html">Down to machine code</a></p></section>
<section class="stop-card"><h2>Three doors</h2><p>The same graph leaves the building in different clothes: ONNX for nearly everything, <code>.pte</code> for phones with ExecuTorch, <code>.aimodel</code> for Apple.</p><p class="go-to"><a href="12_onnx.html">ONNX</a>, <a href="14_executorch.html">ExecuTorch</a>, <a href="15_vendor_runtimes.html">the makers' runtimes</a></p></section>
<section class="stop-card"><h2>Who is fastest?</h2><p>It depends. For this tiny net the differences are overhead, and int8 is slower than float. With yours it will be different. Measure on the device.</p><p class="go-to"><a href="01_why_lower.html">The comparison</a></p></section>
<section class="stop-card"><h2>Is it still the same?</h2><p>The numbers differ a little after every rewrite. So compare: the numbers, then the layers, then the decisions.</p><p class="go-to"><a href="17_parity.html">Is it still the same model?</a></p></section>
<section class="stop-card"><h2>Out of the door</h2><p>With a label that says what it is, how it was made and which tests it passed. And with the old version still on the shelf.</p><p>That was the way down. The chapters take the stairs.</p><p class="go-to"><a href="18_shipping.html">Shipping it</a></p></section>
</div>
</div>
