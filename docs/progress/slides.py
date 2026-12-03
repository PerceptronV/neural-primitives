"""Slide content and spoken script. Build with build.py."""

d.slide(TITLE, notes='We train a model to invent instructions for transforming lists.', kind='cover')
d.text(TITLE.replace(' Programmatic', '\nProgrammatic'),74,189,812,150,size=55,align='center')
timings.append(3)

part('Problem and Motivation','Start with examples.')
topic('Learn neurally-interpreted primitives from task data alone')
page('Learning list primitives from input–output pairs', 13,
     None,
     'These pairs show the same two-place rotation. The model sees the lists, invents an instruction and applies it to another input.')
d.math(r'[2,7,1,8]\mapsto[1,8,2,7]',150,174,660,61)
d.math(r'[5,3,9,4]\mapsto[9,4,5,3]',150,292,660,61)

topic('Prior work — NLI formalism, architecture and future work')
original(11, 'Aside: a common formalism', 19,
         'The generator reads a specification. In our experiment that means three input–output pairs. It emits four symbols. The interpreter sees the query and those symbols, and the loss scores its output list. Neither network sees a program label.')

original(14, 'You’d expect to have…', 19,
         'The generator proposes the whole program at once. The interpreter reads one symbol per step and reuses the same transition. Each step can therefore change the state that the next instruction receives.')

original(37, 'Ways to extend NLI, concretely?', 19,
         'The proposed extensions include separating an operation from its argument, giving useful sequences names, and testing acquisition with a new interpreter. We study the latter two by intervening on the state and changing the learner.')

topic('Hardening, interpretation and perturbation')
page('Three experiments on the learned language', 12, None,
     'We choose one symbol per slot, execute individual symbols to identify operations, then change the training conditions and track their meanings.')
for y, name, meaning in [
    (146, 'Hardening', 'Choose one symbol at each program slot.'),
    (238, 'Interpretation', 'Identify the operations those symbols execute.'),
    (330, 'Perturbation', 'Test which meanings change across seeds or training objectives.'),
]:
    d.text('•  '+name,74,y,227,46,size=27,bold=True)
    d.text(meaning,302,y+2,584,68,size=23)

for top in (186, 278):
    d.line(138, top, 138, top + 33, width=2, arrow=True)

part('Hardening','First, hardening.')
topic('Program hardening versus state hardening')
page('Hardening program slots and list positions', 13, None,
     'The program has three slots over four symbols. The list has four positions over three integers. Hardening picks a maximum in each column, giving B, D, A and the list two, zero, one, two.')

def hardening_example(x, heading, subheading, axis, columns, labels, probabilities, output_label, colour):
    d.text(heading,x,102,386,37,size=27,bold=True)
    d.text(subheading,x,148,393,35,size=19,color=MUTED)
    label_width = 76
    cell_width = 297 / len(columns)
    grid_y, row_height = 231, 148 / len(labels)
    assert len(columns) == len(probabilities)
    d.text(axis,x,197,label_width,29,size=19)
    for col, name in enumerate(columns):
        left = x + label_width + col * cell_width
        d.text(name,left,197,cell_width-4,29,size=19,align='center')
    for row, name in enumerate(labels):
        d.text(name,x+6,grid_y+row*row_height+(row_height-27)/2,51,28,size=20)
    for col, distribution in enumerate(probabilities):
        assert len(distribution) == len(labels) and sum(distribution) == 100
        peak = max(distribution)
        assert distribution.count(peak) == 1
        left = x + label_width + col * cell_width
        for row, probability in enumerate(distribution):
            top = grid_y + row * row_height
            selected = probability == peak
            fill = colour if selected else 'F3F4F3'
            d.box(left,top,cell_width-5,row_height-4,fill,border=fill,rounded=False)
            d.text(f'{probability}%',left,top+(row_height-27)/2,cell_width-5,27,size=19,
                   bold=selected,color='FFFFFF' if selected else '454B4D',align='center')
        center = left + (cell_width-5)/2
        d.line(center,386,center,409,color=colour,width=1.5,arrow=True)
        d.box(left,419,cell_width-5,45,colour,border=colour)
        d.text(labels[distribution.index(peak)],left,425,cell_width-5,33,
               size=25,bold=True,color='FFFFFF',align='center')
    d.text(output_label,x,419,label_width-3,54,size=17,bold=True)

hardening_example(74,'Relaxed program','Choose one symbol for each slot.','Symbol',
                  ['Slot 1','Slot 2','Slot 3'],['A','B','C','D'],
                  [[10,60,20,10],[5,15,10,70],[55,10,25,10]],'Hard\nprogram','356780')
hardening_example(511,'Relaxed list state','Choose one integer per position after each step.','Value',
                  ['Pos. 1','Pos. 2','Pos. 3','Pos. 4'],['0','1','2'],
                  [[10,20,70],[65,20,15],[15,55,30],[25,35,40]],'Hard\nstate','2F725A')

topic('Four training schedules and four validation modes')
page('Validation accuracy at the end of training (%)', 21, None,
     'G is the generator and D is the interpreter. Each arrow gives the final training temperature. Read across a row to evaluate the same weights. At G 0.1 and D 0.5, hardening the program preserves 71.13 percent accuracy. Hardening the state as well brings it down to 49.87 percent.')
d.box(438,139,149,279,BLUE,border='E2EAF0',rounded=False)
d.text('Validation mode',289,91,597,36,size=23,bold=True,align='center')
names=[('G → 0.5 / D → 0.5','baseline'),('G → 0.1 / D → 0.5','program_hardening'),
       ('G → 0.5 / D → 0.1','state_hardening'),('G → 0.1 / D → 0.1','all_hardening')]
rows=[[label,*[f'{100*n/15000:.2f}' for n in values['hardening_correct'][key]]] for label,key in names]
table(['Final training\ntemperatures','Relaxed program /\nrelaxed state','Hard program /\nrelaxed state',
       'Relaxed program /\nhard state','Hard program /\nhard state'],
      rows,[215,149,149,149,150],145,56,20)
d.text('Row 1 ends at 100k updates. Rows 2–4 continue from those weights to 200k.',74,432,812,32,size=20,color=MUTED)

topic('Additional hardening results at the selected checkpoint')
page('Hard programs reach 90.18% at 63k updates', 9,
     'Temperatures at this checkpoint: G ≈ 0.506, D ≈ 0.835  ·  15,000 validation queries',
     'At 63k, hardening the program costs only 0.32 percentage points with relaxed states.')
table(['Program','State','Exact validation accuracy'], [
    ('Relaxed','Relaxed','90.50%'),('Hard','Relaxed','90.18%')
], [224,206,382], 147,59,25)
line('Generator schedule 8 → 0.1',350,21,MUTED)
line('Interpreter schedule 2 → 0.5',389,21,MUTED)

page('Validation accuracy during annealing', 12,
     None,
     'All four modes lose accuracy late in training as both temperatures fall. The markers show where we measured the three hardening modes.')
d.vector(A/'annealing-accuracy.pdf',50,95,860,395)

part('Interpretation','Now, interpretation.')
topic('Qualitative examples of interpreted primitives')
page('Two learnt instructions', 17,
     '63k checkpoint  ·  hard program, relaxed states  ·  first saved uniform query',
     'Here are two instructions on the same query. Symbol 17 reverses the list. Symbol 56 adds five to each integer on these one-hot inputs. Both operations match every uniform test list. Relaxed states keep accuracy high while the hard program lets us name the instruction.')
for label, seq, y in [
    ('Input', r'[22,3,90,51,\ldots,57,39,51,57]',130),
    ('17: Reverse', r'[57,51,39,57,\ldots,51,90,3,22]',220),
    ('56: Add 5', r'[27,8,95,56,\ldots,62,44,56,62]',310),
]:
    d.text(label,74,y+8,219,45,size=25,bold=True)
    d.math(seq,307,y,557,53,size=25)
line('Each instruction produced the expected output on 1,024 / 1,024 uniform lists.',441,21,MUTED)

topic('Execution of a hard program on a relaxed state')
page('Symbol 56 adds five or rotates left by two', 23,
     None,
     'Both states display the same list. Above, each entry puts all its mass on one integer. Below, we move less than one percent to the value three, chosen from the tail naturally left by prefix 433. The same hard symbol now rotates the list instead of adding five. This switch held across all 1,024 fresh lists.')
line('Both states display the same list   [90, 34, 14, 69, 83, 63, …]',140,25)
for y,label,tex,output,fill in [
    (189,'One-hot state',r's_j=\delta_{x_j}','[95, 39, 19, 74, …]   Add 5',GREEN),
    (306,'Value-3 tail',r's_j=(1-\epsilon)\delta_{x_j}+\epsilon\delta_3','[14, 69, 83, 63, …]   Rotate 2',BLUE)]:
    d.text(label,74,y,250,35,size=22,bold=True)
    d.math(tex,74,y+38,286,43,size=22)
    d.box(391,y+11,90,58,YELLOW);d.text('56',397,y+23,78,38,size=27,align='center')
    d.line(362,y+40,389,y+40,arrow=True);d.line(482,y+40,522,y+40,arrow=True)
    d.box(527,y+6,356,73,fill);d.text(output,535,y+28,340,40,size=22,align='center')
d.text('Prefix 433 leaves probability mass on 3.',74,419,812,32,size=20)
d.text('Injecting ε ≈ 0.00686 reproduces the rotation on 1,024 / 1,024 lists.',74,456,812,32,size=20)

page('Program [433, 56] rotates a list left by two', 13, None,
     'Follow the highlighted pair. Symbol 433 preserves the argmax list. Symbol 56 then moves the first two values to the end. Both examples execute the learned symbols with relaxed states.')
d.text('Per-position argmax',74,101,812,36,size=22,color=MUTED)
for label, y, values_row in [
    ('Input', 150, [22, 3, 90, 51, 44, 22, 25, 19, 43, 68, 97, 92, 33, 57, 66, 34, 57, 39, 51, 57]),
    ('After 433', 189, [22, 3, 90, 51, 44, 22, 25, 19, 43, 68, 97, 92, 33, 57, 66, 34, 57, 39, 51, 57]),
    ('After 56', 228, [90, 51, 44, 22, 25, 19, 43, 68, 97, 92, 33, 57, 66, 34, 57, 39, 51, 57, 22, 3]),
    ('Input', 307, [12, 99, 76, 54, 27, 48, 30, 62, 46, 71, 30, 54, 88, 13, 97, 73, 49, 50, 85, 8]),
    ('After 433', 346, [12, 99, 76, 54, 27, 48, 30, 62, 46, 71, 30, 54, 88, 13, 97, 73, 49, 50, 85, 8]),
    ('After 56', 385, [76, 54, 27, 48, 30, 62, 46, 71, 30, 54, 88, 13, 97, 73, 49, 50, 85, 8, 12, 99]),
]:
    d.text(label,74,y,112,31,size=21,bold=True)
    wrap_start = 18 if label=='After 56' else 0
    d.box(188+35*wrap_start,y-3,70,31,BLUE,border=BLUE,rounded=False)
    for j,value in enumerate(values_row):
        d.text(str(value),188+35*j,y,35,31,size=21,align='center')
line('Both examples start with a one-hot list and keep the intermediate state relaxed.',448,20,MUTED)

topic('A context-dependent primitive with an unresolved rule')
page('Symbol 80 responds to values at other positions', 27,
     None,
     'On one-hot lists, 80 adds one. A value-three tail revealed context dependence in 445 of 2,048 surrounding-list replacements. Here only input eleven changes. Repeating that exact edit changes output five in 77 percent of pairs. Sometimes it tracks input eleven, and which value we put there matters.')
d.text('Program [80] with a 0.686% tail on value 3. Only input 11 changes (59 → 57).',74,92,812,34,size=22)
d.text('Position',74,141,112,24,size=16,color=MUTED)
for pos in range(1,21):
    x = 185 + (pos-1)*35
    if pos in (5,11):
        d.box(x,138,35,142,BLUE if pos==5 else YELLOW,border='FFFFFF',rounded=False)
    d.text(str(pos),x,141,35,24,size=16,align='center',color=MUTED)
for label, y, seq in [
    ('Input A',165,[16,1,14,61,35,84,28,29,89,81,59,22,38,39,23,5,51,65,33,31]),
    ('Output A',192,[17,2,15,62,36,85,29,30,90,82,59,23,39,40,26,6,52,66,34,32]),
    ('Input B',226,[16,1,14,61,35,84,28,29,89,81,57,22,38,39,23,5,51,65,33,31]),
    ('Output B',253,[17,2,15,62,57,85,29,30,90,82,58,23,39,40,26,6,52,66,34,32]),
]:
    d.text(label,74,y,110,29,size=20)
    for j,value in enumerate(seq):
        d.text(str(value),185+j*35,y,35,29,size=20,bold=j in (4,10),align='center')
d.text('Same edit in 2,048 fresh list pairs',74,295,812,32,size=24,bold=True)
for x, label, value in [
    (74, 'Output 5 changed', '76.7%'),
    (342, 'Output 5 followed 59 → 57', '36.2%'),
    (621, 'Output 5 switched 36 → 57', '13.7%'),
]:
    d.text(value,x,333,264,40,size=32,color=ARROW,bold=True)
    d.text(label,x,375,268,30,size=19)
d.text('With one-hot inputs, output 5 stayed at 36 in all 2,048 pairs.',74,414,812,32,size=20)
d.text('In 128 more lists per value, output 5 matched input 11 for 52 in 128/128 lists, for 56 in 0/128, and for 57 in 59/128. The general rule is still unknown.',74,456,812,62,size=19)

topic('The 13-symbol executable library')
page('A 13-symbol executable library', 20, None,
     'Twelve active symbols plus skip suffice to execute the rewritten programs. For example, symbol 189 rotates left three positions. Using it twice replaces symbol 18, which rotates left six. We applied all three substitutions before running the frozen interpreter. Every validation output matched the original, and one previously correct familiar-test answer changed.')
d.text('12 active symbols plus skip. Actions observed on uniform one-hot lists.',74,94,812,35,size=22)
library_columns = [
    (74, [
        (0,'Skip',''), (17,'Reverse',''), (80,'Add 1',''), (84,'Add 2',''),
        (475,'Add 3',''), (179,'Add 4',''), (56,'Add 5',''),
        (149,'Even indices, then odd (0-based)',''),
    ]),
    (425, [
        (318,'Rotate left 1',''), (189,'Rotate left 3','[18] → [189, 189]'),
        (106,'Rotate left 7',''), (202,'Rotate left 8','[134] → [202, 318]'),
        (433,'Keep argmax, leave\nmass on 3','[437] → [433]'),
    ]),
]
for x,entries in library_columns:
    d.text('Symbol',x,138,72,27,size=19,bold=True)
    d.text('Observed action',x+75,138,180,27,size=19,bold=True)
    d.line(x,165,407 if x==74 else 886,165,color='BCCDC7',width=1)
    for row,(symbol,action,substitution) in enumerate(entries):
        y=174 + 31*row
        d.text(f'[{symbol}]',x,y,68,28,size=20)
        d.text(action,x+75,y,253 if x==74 else 175,52,size=18)
        if substitution:
            d.text(substitution,681,y,205,28,size=19)
d.text('Old → replacement',681,138,205,27,size=19,bold=True)
d.text('Rewritten programs matched the original outputs on 15,000/15,000 validation queries and 29,999/30,000 familiar test queries.',74,448,812,64,size=19)

page('Learning phrases', 20, None,
     'Exact integer programming selected phrases from ten thousand generated symbol sequences. Repeated skips account for much of the shortening. Removing skips first makes active phrases visible. With eight extra entries the fit selects 433 followed by 56, the same rotation we identified by execution.')
d.text('Average program length',356,125,530,26,size=20,bold=True,align='center')
table(['Input to phrasebook','Literals only','+4 phrases','+8 phrases'],[
    ('All four slots','4.000','2.348','1.965'),
    ('Skips removed','1.256','1.083','0.914'),
], [282,189,170,171],157,row_height=48,font=22)
d.text('Eight added phrases',74,317,812,28,size=21,bold=True)
for y,label,phrases in [
    (358, 'All four slots', [[0, 0], [0, 0, 0], [0, 0, 84, 0], [0, 80, 56, 0], [0, 84, 56, 0], [0, 179, 56, 0], [0, 475, 56, 0], [433, 0, 0]]),
    (431, 'Skips removed', [[80, 56], [84, 56], [179, 56], [433, 56], [433, 84], [433, 179], [433, 475], [475, 56]]),
]:
    d.text(label,74,y,171,26,size=20)
    for i,phrase in enumerate(phrases):
        d.text(str(phrase),252+158*(i%4),y+29*(i//4),153,26,size=20)

page('Accuracy after phrase-boundary hardening', 20, None,
     'Seed zero solves two of thirty thousand held-out composition queries when it must infer the entire program. When we supply both component programs for all 529 ordered pairs, the interpreter reaches 83.73 percent with the labelled join and 83.16 percent with learned phrase boundaries.')
d.text('Inferred programs',337,116,419,28,size=21,bold=True,align='center')
d.text('Supplied programs',756,116,130,28,size=17,bold=True,align='center')
table(['State hardening','Validation','Familiar test','Composition','All held out','All 529 pairs'],[
    ('Relaxed throughout','90.18%','90.92%','0.007%','54.41%','83.72%'),
    ('After every symbol','71.61%','73.99%','0.007%','43.92%','55.01%'),
    ('Supervised operation boundary','90.18%','90.92%','—','—','83.73%'),
    ('Learned phrases · skips removed · +8','90.10%','90.86%','0.007%','54.37%','83.16%'),
], [263,99,104,113,103,130],161,row_height=49,font=17)
d.text('Composition tasks contain 2–4 operations. Their inferred codes have no labelled internal boundaries.',74,434,812,58,size=18,color=MUTED)

topic('Quantitative interpretation of composition and phrase boundaries')
page('Hardening between operations preserves accuracy', 26,
     None,
     'Join any two of the 21 competent operations. Hardening between complete operations preserves over 99.8 percent accuracy in both seeds. Hardening every symbol breaks many compositions. We supplied the component programs. Direct inference on held-out compositions solved just two of thirty thousand queries.')
d.text('For each labelled operation, take its most frequent program after removing skips.',74,91,812,34,size=22)
d.text('The table covers all 441 ordered pairs of the 21 individually competent operations.',74,130,812,30,size=20)
for x,w,label,fill in [(74,246,'[433, 56]  Rotate left 2',BLUE),(345,250,'Harden the list state',YELLOW),(620,212,'[17]  Reverse',GREEN)]:
    d.box(x,176,w,47,fill)
    d.text(label,x+5,186,w-10,30,size=20,align='center')
d.line(320,199,344,199,arrow=True)
d.line(595,199,618,199,arrow=True)
table(['State projection','Seed 0','Seed 1'],[
    ('Relaxed throughout','99.97%','99.84%'),
    ('At the join between programs','99.99%','99.88%'),
    ('After every symbol','65.53%','57.99%')],[422,195,195],236,50,23)

d.text('Across all 529 pairs, boundary accuracy is 83.73% and 83.64%, including the two failed operations.',74,448,812,26,size=17,color=MUTED)
d.text('Seed 0 directly infers the answer on 2 / 30,000 held-out composition queries.',74,477,812,24,size=16,color=MUTED)

topic('Program meaning across interpreter checkpoints')
page('Program meaning across interpreter checkpoints', 20, None,
     'Both axes are interpreter checkpoints. We execute the same hard program on the same input at each checkpoint and compare the entire output list. Agreement is 85 percent between 60k and 70k, and 52 percent between 80k and 90k. A match counts even when both outputs are wrong.')
d.vector(A/'interpreter-self-consistency.pdf',47,88,507,432)
d.text('Same input, same hard program',566,136,325,66,size=26,bold=True)
d.text('Each cell gives the percentage of 2,121 fixed input/program pairs with identical 20-value outputs at both checkpoints.',566,210,322,124,size=22)
d.text('60k and 70k',566,362,191,37,size=22)
d.text('85.38%',755,358,129,43,size=27,color=ARROW,bold=True)
d.text('80k and 90k',566,413,191,37,size=22)
d.text('52.15%',755,409,129,43,size=27,color=ARROW,bold=True)

part('Perturbation','Finally, perturbation.')
topic('Comparison with primitives reported in the NLI paper')
page('Left rotations in NLI and our first seed', 15,
     None,
     'The paper reports tokens for shifts by one and two. Our seed uses a single instruction for one place. For two, a prefix changes what the next instruction does.')
table(['Operation','Published Shift-L primitives','Our seed 0'], [
    ('Rotate left 1','231','[318]'),('Rotate left 2','476','[433, 56]')
], [230,330,252], 141,66,23)
d.text('In the paper’s two-place worked example, the program repeats 231. Token 476 also supplies a two-place shift inside longer programs.',74,382,812,70,size=21,color=MUTED)

topic('Comparison of primitives across independent training seeds')
page('Two seeds encode the same operations differently', 22,
     None,
     'The second seed uses one token for rotate-two, and repeats 31 for add-five. After the first 31, probability is split between plus two and plus three. Hardening that state drops exact accuracy from 1,021 out of 1,024 to zero.')
table(['Operation','Seed 0','Seed 1'],[
    ('Rotate left 2','[433, 56]','[144]'),
    ('Increment 5','[56]','[31, 31]'),
    ('Reverse','[17]','[88]')],[290,261,261],111,48,25)
d.math(r'F_{31}(x)_j\approx p_j\,\delta_{x_j+2}+(1-p_j)\,\delta_{x_j+3}',100,313,760,50,size=27)
d.text('If the input is 10, the first 31 puts probability on 12 and 13.',74,375,812,54,size=20)
d.text('Applying 31 twice adds five on 1,021 / 1,024 lists. Hardening between steps gives 0 / 1,024.',74,428,812,52,size=20)
d.text('Both models use 16 symbols and score about 91% on ID lists.',74,481,812,35,size=18,color=MUTED)

topic('Meta-learning objective with a fresh interpreter')
page('Meta-training with a fresh interpreter each episode', 25,
     None,
     'In the list pilot, a fresh interpreter takes four SGD steps. The generator reads three examples per task. On eight separate queries we average the negative log probability of the correct integer over all 160 positions, differentiating through all four updates to train the generator.')
for x,w,label,fill in [(74,193,'Initialise D',BLUE),(323,248,'Teach D for 4 steps',GREEN),(623,260,'Score on new queries',YELLOW)]:
    d.box(x,122,w,58,fill);d.text(label,x+7,138,w-14,40,size=23,align='center')
d.line(268,151,321,151,arrow=True);d.line(572,151,622,151,arrow=True)
d.math(r'\min_\phi\ \mathbb{E}_{\theta_0,B,Q}\!\left[\mathcal{L}_{Q}\!\left(\theta_4(\phi,B),\phi\right)\right]',90,207,780,62,size=30)
d.math(r'\mathcal{L}_{Q}(\theta,\phi)=-\frac{1}{8\,\cdot\,20}\sum_{i=1}^{8}\sum_{j=1}^{20}\log\,\hat{p}_{ij}(y_{ij})',84,290,792,70,size=28)
d.math(r'\hat{p}_{ij}(v)=\left[D_\theta\!\left(x_i,G_\phi(S_i)\right)\right]_{j,v}',130,375,700,51,size=25)
d.text('For each of 8 new queries, score the probability of the correct integer at each of its 20 positions.',74,450,812,64,size=21)

topic('Known primitives across meta-learning episodes and additional acquisition results')
page('Generator codes during meta-training', 24,
     None,
     'Start two meta-training streams from the same list generator. Across 32 outer episodes, add-five always keeps its original program. A few rotate-two examples switch. In stream B, rotate-one takes the parent’s pair-swap phrase. After four learner updates all 16 fresh interpreters remain at zero exact accuracy.')
d.text('Number of input/outputs matched',426,107,460,33,size=22,bold=True,align='center')
table(['Task / run','Program','Start','8 updates','16 updates','32 updates'],[
    ('Add 5 · A and B','[0, 0, 56, 0]','32','32','32','32'),
    ('Rotate 2 · A','[433, 0, 0, 56]','32','29','29','29'),
    ('','[0, 0, 0, 56]','0','2','2','2'),
    ('','[437, 0, 0, 56]','0','1','1','1'),
    ('Rotate 2 · B','[433, 0, 0, 56]','32','31','28','28'),
    ('','[0, 0, 0, 56]','0','1','3','3'),
    ('','[437, 0, 0, 56]','0','0','1','1'),
],[174,178,91,117,125,127],148,31,20)
d.text('With 16 paired interpreters, all three generators gave 0% exact list accuracy after four learner updates.',74,470,812,52,size=18)
