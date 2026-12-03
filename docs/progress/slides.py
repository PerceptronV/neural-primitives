"""Slide content and spoken script. Build with build.py."""

d.slide('What does a learned instruction do?', notes='What does a learned instruction do?', kind='cover')
d.text('What does a learned instruction do?',80,171,800,155,size=56,align='center')
d.text('Learning and interpreting a language for list operations',74,328,812,42,size=25,align='center')
timings.append(3)

part('Problem and Motivation','Start with examples.')
page('Learning instructions from examples', 18,
     'Controlled list tasks  ·  20 positions, values 0–99  ·  Research progress  ·  3 December 2026',
     'Suppose a model sees these two examples of rotating a list. We want it to invent an instruction it can use on another input. Can that instruction be discrete? Can we tell what it does? And what happens to it when we change the interpreter?')
line('Learn programmatic primitives from task examples alone.',119,30)
d.math(r'[2,7,1,8]\mapsto[1,8,2,7]',150,210,660,61)
d.math(r'[5,3,9,4]\mapsto[9,4,5,3]',150,302,660,61)
line('Hardening     →     Interpretation     →     Perturbation',423,26,ARROW)

page('From examples to an executable programme', 23,
     'Adapted from the NLI talk, slides 11, 14 and 37  ·  Macfarlane et al., ICLR 2026',
     'In NLI, the generator reads examples and proposes a programme. We give it three example pairs. The interpreter takes a new list and runs the same learned transition for each symbol in turn. Only the answers supervise training. The original talk asked whether a useful sequence of symbols could become a library entry. Where would we put its boundaries?')
d.vector(A/'interface.pdf',74,94,812,131)
d.math(r'M(S,x)=D_\theta(x,G_\phi(S))',222,225,516,35,size=24)
d.vector(A/'recurrence.pdf',74,267,812,90)
d.text('Can a sequence become a library entry?',74,392,558,60,size=27)
d.vector(A/'library.pdf',590,389,291,55)

part('Hardening','First, hardening.')
page('Where can we take the argmax?', 33,
     '4 slots × 512 symbols  ·  15,000 validation queries per cell  ·  exact whole-list accuracy (%)',
     'Each row fixes the weights. Columns harden the programme, the state after each instruction, or both. With only the generator cooled, programme projection preserves 71 percent accuracy. Hardening each list position then costs 21 points. The parent had 100k updates and its continuations had 200k. We interpret a separate from-scratch run that retained 90.18 percent validation accuracy with hard programmes and soft states.')
d.text('Hard programmes choose one symbol per slot. Hard states choose one value per position.',74,103,812,56,size=21)
d.box(465,204,140,227,BLUE,border='E2EAF0',rounded=False)
d.text('Training temperatures',74,171,290,33,size=22,bold=True)
d.text('Validation programme / state',383,171,495,33,size=22,bold=True,align='center')
names=[('Parent  .5 / .5','baseline'),('Cool G  .1 / .5','program_hardening'),('Cool D  .5 / .1','state_hardening'),('Cool both  .1 / .1','all_hardening')]
rows=[[lab,*[f'{100*n/15000:.2f}' for n in values['hardening_correct'][key]]] for lab,key in names]
table(['G / D endpoint','Soft / soft','Hard / soft','Soft / hard','Hard / hard'],rows,[253,139,140,140,140],215,44,22)
line('Parent at 100k after G 8 → .5 and D 2 → .5. Each continuation runs to 200k.',452,20,MUTED)

part('Interpretation','Now, interpretation.')
page('One hard symbol, two outcomes', 36,
     'Interpretation  ·  selected 63k checkpoint  ·  hard programme, soft states  ·  arithmetic modulo 100',
     'Here is a real input. Each position in the upper state puts all its probability on the displayed integer. Below, we move less than one percent to the value three. Every argmax stays the same. Now execute hard symbol 56. Above, it adds five. Below, it rotates the list left by two. We chose three because the learned prefix 433 naturally puts mass there. This small edit reproduced the rotation on all 1,024 fresh lists.')
d.text('63k checkpoint, hard programme   ·   90.18% validation with soft states, 71.61% with hard states',74,101,812,33,size=19,color=ARROW)
line('Both states display the same list   [90, 34, 14, 69, 83, 63, …]',140,25)
for y,label,tex,output,fill in [
    (189,'One-hot state',r's_j=\delta_{x_j}','[95, 39, 19, 74, …]   Add 5',GREEN),
    (306,'Value-3 tail',r's_j=(1-\epsilon)\delta_{x_j}+\epsilon\delta_3','[14, 69, 83, 63, …]   Rotate 2',BLUE)]:
    d.text(label,74,y,250,35,size=22,bold=True)
    d.math(tex,74,y+38,286,43,size=22)
    d.box(391,y+11,90,58,YELLOW);d.text('56',397,y+23,78,38,size=27,align='center')
    d.line(362,y+40,389,y+40,arrow=True);d.line(482,y+40,522,y+40,arrow=True)
    d.box(527,y+6,356,73,fill);d.text(output,535,y+28,340,40,size=22,align='center')
line('Prefix 433 leaves mass on value 3. We inject ε ≈ 0.00686.',445,22,MUTED)

page('How far does the tail reach?', 25,
     'Frozen symbol 56  ·  1,024 new lists  ·  random subsets of positions receive the same tail',
     'The blue curve follows positions that received no tail themselves. When half the list is tagged, 93 percent of those positions output the rotated value, counting cases where rotation and addition disagree. The two curves almost coincide. The tail can affect positions elsewhere in the list.')
d.vector(A/'partial-tag.pdf',74,119,812,294)
line('With half the list tagged, 93% of untagged positions follow the rotation.',440,23)

page('An instruction we can only partly explain', 28,
     'Frozen symbol 80  ·  2,048 held-out pairs with the value-3 tail  ·  positions numbered from 1',
     'Symbol 80 adds one on every ordinary test list. With the same tail, it gets harder to describe. Here we change only position eleven, from 59 to 57. At position five, the input stays 35, yet the output changes from 36 to 57. Across 2,048 pairs with resampled context, 445 focal answers changed. We can demonstrate nonlocal dependence. Its full rule remains open.')
d.text('Symbol 80 can change an output six places from the edited input.',74,117,812,53,size=27)
table(['Input at position 5','Input at position 11','Output at position 5'],[
    ('35','59','36'),('35','57','57')],[277,263,272],200,58,25)
line('On paired lists, 445 / 2,048 focal answers change when we resample the context.',408,21)
line('With one-hot inputs, all 2,048 pairs retain the same focal answer.',456,20,MUTED)

page('What do the compact dictionary entries mean?', 24,
     'Minimum exact phrase vocabulary  ·  29 raw programmes in 10,000 training episodes  ·  16 singleton entries',
     'Our smallest exact dictionary has sixteen entries. Each expands to one original symbol under our tie-break. Take compact entry five. Alone, it adds two. Following entry thirteen, it swaps adjacent pairs. Entry three similarly changes from adding five to rotating by two. Both skip slots survive decompression.')
table(['Compact ID','Original symbol','Alone','Following compact 13'],[
    ('3','56','Add 5','Rotate 2  ·  1,024 / 1,024'),
    ('5','84','Add 2','Swap pairs  ·  1,022 / 1,024')],[136,164,190,322],138,53,21)
d.math(r'[13,0,0,5]\ \longmapsto\ [433,0,0,84]',119,329,722,59,size=31)
d.text('Exact decompression keeps the four slots. Alone, compact 13 preserves the visible list.',74,426,812,54,size=21,color=MUTED)

page('What happens when we replace a symbol by a phrase?', 26,
     '13-symbol executable library, including skip  ·  1,024 uniform lists and 256 binary lists  ·  frozen interpreter',
     'Now let the dictionary change the symbols themselves. Rotate-six becomes two rotate-threes. Rotate-nine becomes eight then one. Both rewrites agree perfectly on uniform lists. Restrict inputs to zero and 99, though, and the two implementations of rotate-nine agree on only 24 of 256 lists. The replacement actually gets more right. Their equivalence depends on the input distribution.')
table(['Original → phrase','Meaning on uniform lists','Agreement on binary lists'],[
    ('[18] → [189, 189]','Rotate 3, then 3','256 / 256'),
    ('[134] → [202, 318]','Rotate 8, then 1','24 / 256')],[256,284,272],140,57,22)
line('On binary lists, the rotate-9 rewrite improves exact answers from 17 to 158 / 256.',350,22)
d.text('Both rewrites preserve every output on the 1,024 uniform lists. The complete library loses one correct familiar-test query in 30,000.',74,418,812,61,size=19,color=MUTED)

page('Hardening between operations preserves accuracy', 29,
     '21 individually competent operations × 21 ordered pairs × 128 common inputs per seed  ·  known operation boundaries',
     'Join any two of the 21 individually competent operations. Hardening only between them preserves over 99.8 percent accuracy in both seeds. Doing it after every symbol breaks many compositions. We supplied the two programmes. Asked to infer held-out compositions directly, the first generator solved just two of thirty thousand queries.')
d.math(r'x\ \longrightarrow\ F_a(x)\ \longrightarrow\ H(F_a(x))\ \longrightarrow\ F_b(H(F_a(x)))',78,134,804,69,size=27)
table(['State projection','Seed 0','Seed 1'],[
    ('Soft throughout','99.97%','99.84%'),
    ('After each complete operation','99.99%','99.88%'),
    ('After every symbol','65.53%','57.99%')],[422,195,195],236,50,23)

d.text('Across all 529 pairs, boundary accuracy is 83.73% and 83.64%, including the two failed operations.',74,448,812,26,size=17,color=MUTED)
d.text('Seed 0 directly infers the answer on 2 / 30,000 held-out composition queries.',74,477,812,24,size=16,color=MUTED)

page('Can we find the boundary from execution alone?', 26,
     'Unlabelled phrase discovery  ·  256 calibration lists, 1,024 held-out lists  ·  training-derived continuations',
     'Hide the operation names. After each candidate phrase, harden the state and run a bank of continuations. Keep phrases with at least 99 percent average output agreement. This keeps 433 and 56 together. Coverage reaches 100 and 87 percent on the two samples. Unseen continuations remain an open test.')
d.text('For a candidate phrase, compare each continuation from two states.',74,105,812,42,size=23)
d.math(r'D_c(s)\quad \mathrm{and}\quad D_c(H(s)),\qquad s=D_h(x)',115,161,730,52,size=27)
table(['Dictionary result','Seed 0','Seed 1'],[
    ('Phrases','20','16'),('Sampled episodes covered','10,000 / 10,000','8,695 / 10,000')],[396,208,208],255,49,23)
d.text('Seed 0 learns a rotate-left-2 phrase [433, 56] and a pair-swap phrase [433, 84].',74,438,812,48,size=21,color=ARROW)

page('Does the same task get the same code?', 25,
     '512 fixed training episodes  ·  5,564 same-operation pairs and 125,252 different-operation pairs  ·  4×512 run',
     'Compare two sets of examples for the same task. At ten thousand updates the generator always agrees, even across different tasks. At 63k, agreement is 99 percent within tasks and half a percent across tasks. The generator now distinguishes operations. The interpreter can still drift. For fixed inputs and codes, whole-output agreement between neighbouring checkpoints falls from 85 percent to 52.')
d.vector(A/'episode-agreement.pdf',74,112,812,284)
line('At fixed (x, z), output agreement falls from 85% to 52%.',424,24)
d.text('Adjacent interpreters at 60–70k and 80–90k. 2,121 fixed input/code pairs. Interpreter temperature 1.',74,463,812,34,size=18,color=MUTED)

part('Perturbation','Finally, perturbation.')
page('A second seed finds another vocabulary', 28,
     'Perturbation  ·  NLI Fig. 2 (Shift-L) and two independently trained list interpreters  ·  skip instructions omitted',
     'In its Shift-L experiment, NLI reports a symbol for a two-place rotation. Our first seed uses a prefix and 56 for that shift. Our second uses a single symbol, 144. For adding five, the second seed uses 31 twice. Its intermediate state puts almost all mass on plus two and plus three. Projecting it to one integer drops exact accuracy from 1,021 out of 1,024 to zero.')
table(['Operation','NLI paper','Our seed 0','Our seed 1'],[
    ('Rotate left 2','[476]','[433, 56]','[144]'),
    ('Increment 5','—','[56]','[31, 31]'),
    ('Reverse','—','[17]','[88]')],[210,185,205,212],140,56,25)
d.math(r'F_{31}(x)_j\approx p_j\,\delta_{x_j+2}+(1-p_j)\,\delta_{x_j+3}',100,376,760,61,size=27)
line('Both models use 16 symbols and score about 91% on ID lists.',451,22,MUTED)

page('What if the interpreter must learn from scratch?', 25,
     'Our meta-training objective  ·  motivated by the fresh-interpreter test in the NLI talk, slide 37',
     'Now we change the learning pressure. Each outer episode starts with a fresh interpreter. It takes K gradient steps on examples encoded by the generator. We score it on separate queries, then differentiate that loss through the K updates to change the generator. Does a generator under this pressure choose different programmes for familiar operations?')
d.text('Each outer episode',74,120,812,42,size=26,bold=True)
for x,w,label,fill in [(74,193,'Initialise D',BLUE),(323,248,'Teach D for K steps',GREEN),(623,260,'Score on new queries',YELLOW)]:
    d.box(x,196,w,73,fill);d.text(label,x+7,220,w-14,42,size=23,align='center')
d.line(268,232,321,232,arrow=True);d.line(572,232,622,232,arrow=True)
d.math(r'\min_\phi\ \mathbb{E}_{\theta_0,\,B,\,Q}\left[\mathcal{L}_{Q}\left(D_{\theta_K(\phi,B)},G_\phi\right)\right]',100,315,760,72,size=31)
line('The query loss updates G through all K learner steps.',432,24)

page('Which programmes survive meta-training?', 36,
     'List pilot  ·  one competent parent G, two independent meta-training streams  ·  4 SGD steps per fresh D',
     'We started two short runs from the same generator. Add-five kept its original code on every example. A few rotate-two examples switched away. In stream B, the most frequent rotate-one programme even became the phrase the original interpreter reads as pair swap. Did that make the language easier to learn? Across 16 paired fresh interpreters, all three generators still gave zero exact accuracy after four learner updates. The pilot shows reassignment. Any acquisition benefit remains unresolved.')
d.text('Validation episodes using the original modal programme (out of 32)',74,112,812,48,size=23)
table(['Operation / stream','Start','8 episodes','16','32'],[
    ('Add 5  ·  both streams','32','32','32','32'),
    ('Rotate 2  ·  stream A','32','29','29','29'),
    ('Rotate 2  ·  stream B','32','31','28','28')],[300,118,145,123,126],186,52,23)
d.math(r'\mathrm{Rotate\ 1}\quad [318]\ \longrightarrow\ [433,84]',74,392,812,40,size=26)
d.text('Stream B. The parent reads the new phrase as pair swap.',74,442,812,29,size=19,align='center')
d.text('After four learner updates, all three generators give 0% exact accuracy with 16 fresh interpreters.',74,479,812,23,size=15,color=MUTED)

page('What does easier acquisition buy?', 27,
     'Shape selection  ·  two independent parent generators, three paired fresh D per endpoint  ·  bidirectional accuracy',
     'Shape selection gives us a longer test. A generator describes a target to an interpreter choosing among seven candidates. For both parent generators, meta-training helped new interpreters at 32 updates. At 16,384, both advantages reversed. On lists, our clearest reusable unit was a whole operation. The next test is whether a new interpreter can acquire those phrases and use them in unfamiliar compositions.')
d.vector(A/'acquisition.pdf',74,109,812,268)
line('Early gains of 2.6–10.5 points reversed to losses of 2.5–8.5 points.',392,23)
line('Can a fresh interpreter learn phrases that still compose?',447,26,ARROW)
