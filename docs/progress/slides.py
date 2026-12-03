"""Canonical slide cells; build.py executes them in storyline.json order."""

# %% Learning languages worth learning
d.slide('Learning languages worth learning',source='Research progress · 3 December 2026 · language-regularisation / autoresearch',notes='Completed exploratory synthesis. New primary studies, fixed adaptive controls and retained negative outcomes are verified; seed scope and close precedents limit publication claims.')
d.text('Can a learned interface become reusable computation?',74,113,800,80,size=31)
d.math(r'\hat y=D_\theta\!\left(x,G_\phi(S)\right)',110,215,740,105,size=44)
d.text('Learn it. Execute it. Teach it to someone new.',74,370,812,50,size=29)
d.text('Integer lists · visual concepts · independent interpreters',74,434,812,35,size=23,color=MUTED)

# %% Three questions, one interface
d.slide('Three questions, one interface',source='This investigation: three coordinated, controlled studies; complete failures remain in the ledger.')
card(74,135,250,230,'1. Acquisition','Does teaching a new interpreter change the language?',GREEN)
card(355,135,250,230,'2. Execution','Can shared operations improve visual generalisation?',BLUE)
card(636,135,250,230,'3. Meaning','What does a symbol do—and when does its meaning change?',YELLOW)
statement('Accuracy is a starting point. Transfer is the harder test.')

# %% Aside: our common formalism
d.slide('Aside: our common formalism',source='User-specified formalism; S is the specification or goal evidence, x is the query.')
d.text('A program has L symbols from a vocabulary of size V.',74,112,812,42,size=26)
d.math(r'z=(z_1,\ldots,z_L),\qquad z_\ell\in\mathcal{A},\qquad |\mathcal{A}|=V',110,164,740,55,size=31)
for x,w,title,tex,fill in [(74,142,'Specification','S',GREEN),(250,160,'Generator',r'G_\phi',GREEN),(444,132,'Program','z',YELLOW),(610,160,'Interpreter',r'D_\theta',BLUE),(804,82,'Output',r'\hat y',BLUE)]:
    d.box(x,269,w,74,fill);d.text(title,x+4,277,w-8,26,size=19,align='center');d.math(tex,x+8,306,w-16,28,size=25)
for x1,x2 in [(216,250),(410,444),(576,610),(770,804)]:d.line(x1,306,x2,306,arrow=True)
d.box(625,383,130,49,'FFFFFF');d.math('x',635,389,110,35,size=25);d.line(690,383,690,343,arrow=True)
d.math(r'M(S,x)=D_\theta(x,G_\phi(S))',100,450,750,42,size=30)

# %% Two task families
d.slide('Two task families',source='Controlled lists: 23 named operations in 7 families. Shapes: colour × size × shape, with held-out combinations.')
d.text('Integer-list transformations',74,118,390,38,size=28)
d.math(r'[2,7,1,8]\mapsto[7,1,8,2]',74,180,390,55,size=28)
d.math(r'[5,3,9,4]\mapsto[3,9,4,5]',74,245,390,55,size=28)
d.text('Infer the rule from I/O examples.',74,335,390,55,size=24)
d.text('Visual object selection',520,118,365,38,size=28)
for i in range(4):d.image(F/f'shape-example-{i}.png',520+(i%2)*160,170+(i//2)*133,130,130)
statement('Neither model receives the hidden operation or factor labels.')

# %% What would a useful language buy us?
d.slide('What would a useful language buy us?',source='These are separate empirical claims, not consequences of having discrete tokens.')
for y,num,title,formula in [(135,'1','Solve a new input',r'D_\theta(x,G_\phi(S))\approx f(x)'),(246,'2','Combine known behaviours',r'D_\theta(x,z_b\circ z_a)\approx f_b(f_a(x))'),(357,'3','Teach a fresh interpreter',r'\theta_0\sim P_0\quad\longrightarrow\quad\theta_K')]:
    d.text(num,78,y,50,50,size=36,color=ARROW);d.text(title,150,y,315,45,size=27);d.math(formula,470,y-5,405,70,size=28)

# %% Inside a learned interpreter
d.section(1,'Inside a learned interpreter','What the programme says, what the state carries, and what can be reused.')

# %% Familiar tasks are learnable
d.slide('Familiar tasks are learnable',source='NLI best hard-ID diagnostic checkpoint; shape original G with 5 fresh D at fixed 8,192 updates. Different tasks/budgets.')
card(74,140,390,240,'Integer lists','Hard programs · soft interpreter',BLUE)
d.text('90.92%',98,247,340,75,size=58,align='center')
card(496,140,390,240,'Shape selection','Frozen language · fresh interpreters',GREEN)
d.text('99.66%',520,247,340,75,size=58,align='center')
statement('A strong pair does not yet establish reusable semantics.')

# %% The failures narrowed the question
d.slide('The failures narrowed the question',source='Retained exploratory runs: original robotics controls; categorical LM pilot; hard-STE NLI. No universal architecture claim.')
headers=[('Experiment',74,300),('Observed result',400,220),('What it exposed',655,230)]
for t,x,w in headers:d.text(t,x,130,w,35,size=23,bold=True)
for y,a,b,c in [(190,'Robot grasping controls','0–1% success','Perception/control competence'),(270,'Categorical LM pilot','PPL ≈ 2,217','Optimisation and information flow'),(350,'Hard-STE list induction','0% exact outputs','A brittle training channel')]:
 d.text(a,74,y,300,65,size=25);d.text(b,400,y,220,65,size=25);d.text(c,655,y,230,65,size=23)
statement('We need evidence about mechanisms, not a winning label.')

# %% Search helps—but hardening can hurt
d.slide('Search helps—but hardening can hurt',source='1,000 paired OOD tasks; 3,000 queries. One training seed. Hardening projects a soft-selected program after search.')
d.vector(F/'nli-search.pdf',74,126,812,310)
statement('A categorical training interface is not the same as hard execution.')

# %% There are two places to discretise
d.slide('There are two places to discretise',source='Separate temperatures/distributions: V program symbols; 100 integer values plus one padding category in each list position.')
card(74,140,390,205,'Program slot','Which operation should execute?',YELLOW)
card(496,140,390,205,'List position','Which value is currently stored?',BLUE)
d.math(r'q_\ell\in\Delta^{V-1}',105,240,328,55,size=33)
d.math(r's_{\ell,j}\in\Delta^{100}',530,240,325,55,size=33)
d.math(r'H(p)=\operatorname{onehot}(\arg\max p)',190,380,580,55,size=33)
statement('Hard program + soft state is a distinct computational system.')

# %% Discover a large library; execute a small one
d.slide('Discover a large library; execute a small one',source='Frozen best63k NLI diagnostic. Exact active-symbol compaction; 13-entry executable basis uses a rewrite table.',notes='The13-entry basis is empirically equivalent only on the evaluated task distribution, with oneIDregression. Later state-protocol findings warn that equal standalone I/O does not guarantee equal behaviour in arbitrary continuations. No global minimality or contextual equivalence claim.')
for x,n,label,fill in [(110,'512','Training vocabulary',GREEN),(385,'16','Active hard symbols',YELLOW),(660,'13','Executable basis',BLUE)]:
 d.box(x,165,190,185,fill);d.text(n,x+8,187,174,90,size=64,align='center');d.text(label,x+12,294,166,48,size=21,align='center')
d.line(300,260,385,260,arrow=True);d.line(575,260,660,260,arrow=True)
d.text('16-symbol compaction preserves 75,000 saved predictions.',74,390,812,36,size=25)
d.text('13-entry rewrites preserve validation; one ID query regresses.',74,435,812,40,size=24,color=MUTED)

# %% Teaching initially looked promising
d.slide('Teaching initially looked promising',source='Historical shape result: one generator, two assessment decoders; 32-step meta objective. Inner/assessment batch sizes differed.')
d.text('Mean fresh-interpreter accuracy',74,118,812,40,size=26)
for x,label,a,b in [(74,'Original language','22.2%','99.1%'),(496,'After meta-training','29.3%','95.2%')]:
 d.box(x,180,390,195,GREEN if x==74 else YELLOW);d.text(label,x+20,195,350,40,size=28)
 d.text(a,x+20,251,150,55,size=40);d.text(b,x+210,251,150,55,size=40)
 d.text('32 updates',x+20,313,150,30,size=21,color=MUTED);d.text('2,048 updates',x+210,313,160,30,size=21,color=MUTED)
statement('Was the language easier to learn—or less informative?')

# %% Easy to learn can mean less to learn
d.slide('Easy to learn can mean less to learn',source='Standard conditional cross-entropy decomposition, applied to a learned interface. The identity itself is not a novelty claim.',notes='For fixed trained G and fresh D afterKupdates, expected query cross-entropy equals conditional label entropy plus conditionalKL. The information distribution changes withphi. Our empirical same-board/code entropy is a finite evaluation-distribution floor, not a population estimate or proof allD can attain it. A uniform initialD hasNLLlog7regardlessofG, so higherentropyfloor mechanically reducesinitialexcessNLL; compare totallearningcurves and improvementfrominitialNLL, not lowerexcessalone.')
d.math(r'\mathcal{L}_K(\phi)=H(Y\mid X,Z_\phi)+\mathbb{E}\!\left[\mathrm{KL}\!\left(p_\phi(Y\mid X,Z_\phi)\,\Vert\,D_{\theta_K}\right)\right]',74,143,812,85,size=27)
card(74,280,390,137,'Information lost','Distinctions no interpreter can recover.',YELLOW)
card(496,280,390,137,'Acquisition error','Useful distinctions the new interpreter has not learned.',BLUE)
statement('A short-horizon objective can trade one term against the other.')

# %% A stronger acquisition check
d.slide('A stronger acquisition check',source='Completed: 3 frozen G × 5 paired fresh D; same initial weights/order; 8,192 updates. One historical generator seed.')
d.vector(F/'shape-acquisition.pdf',74,130,812,300)
statement('Both meta-trained interfaces lose overall acquisition area.')

# %% Same code, different intended object
d.slide('Same code, different intended object',source='Actual Meta-32 collision witness from original ID records. The candidate board is identical for both queries.')
w=json.loads((F/'collision-witness.json').read_text())
for i,x in enumerate([100,650]):
 d.image(F/f'collision-goal-{i}.png',x,126,145,145)
 d.text('Goal A' if i==0 else 'Goal B',x,279,145,30,size=23,align='center')
d.math(r'z_A=z_B='+str(tuple(w['code'])).replace(' ',' '),280,173,350,60,size=31)
for i in range(7):
 x=78+i*116;d.image(F/f'collision-candidate-{i}.png',x,337,105,105)
 if i in w['targets']:d.text('A' if i==w['targets'][0] else 'B',x,438,105,28,size=21,bold=True,align='center',color=ARROW)
statement('No interpreter can distinguish these two requests.',y=462)

# %% The accuracy ceiling is measurable
d.slide('The accuracy ceiling is measurable',source='Group records by identical ordered candidate images and identical hard code. Count contradictory targets.')
d.math(r'E_{\min}=\sum_{(x,z)}\left[n(x,z)-\max_y n(x,z,y)\right]',100,112,760,64,size=31)
d.vector(F/'shape-collision-ceilings.pdf',150,187,660,260)
statement('Most of the late ID deficit is already constrained by collisions.')

# %% But some OOD distinctions improve
d.slide('But some OOD distinctions improve',source='Five paired fresh decoders, fixed final 8,192 updates; original exposed OOD task distribution. Diamonds are means.')
d.vector(F/'shape-tradeoff.pdf',140,120,680,317)
statement('Meta-training redistributes useful distinctions; it is not uniformly worse.')

# %% An edit must preserve what it should not change
d.slide('An edit must preserve what it should not change',source='36 training-fitted fixed slot overwrites; disjoint factor contexts at evaluation. 5 final interpreters per language.')
d.vector(F/'shape-edits.pdf',74,127,812,305)
statement('These simple edits reveal little transferable structure.')

# %% An overlooked result: context matters
d.slide('An overlooked result: context matters',source='Five independent continuous encoders; edit vectors fitted on training contexts. Reused OOD corpus; finite evidence.')
d.vector(F/'conditional-geometry.pdf',140,122,680,305)
statement('“Increase size” need not be one global latent direction.')

# %% Learning a language for a new interpreter
d.section(2,'Learning a language for a new interpreter','Information, acquisition speed, and the organisation of a learned code.')

# %% Study 1: preserve competence while teaching
d.slide('Study 1: preserve competence while teaching',source='New paired experiment: full higher-order unroll with a hard-forward surrogate; frozen resident anchor; no factor labels in training.')
d.math(r'\theta_0\sim P_0,\qquad \theta_K=U_K(\theta_0;G_\phi)',110,128,740,64,size=32)
d.math(r'\mathcal{L}_{\rm meta}(\phi)=\mathbb{E}_{\theta_0}\,\mathcal{L}_Q\!\left(D_{\theta_K},G_\phi\right)',95,220,770,64,size=32)
d.box(96,327,768,82,YELLOW)
d.math(r'\mathcal{L}_{\rm meta}(\phi)+\lambda\,\mathcal{L}_Q\!\left(D_{\theta^\star},G_\phi\right)',120,338,720,58,size=32)
statement('Can we retain distinctions without losing the acquisition pressure?')

# %% Change one pressure, keep the comparison paired
d.slide('Change one pressure, keep the comparison paired',source='Registered before outcomes. Two outer seeds conditional on one competent parent; 3 fresh assessment D per learned G.')
for x,title,body,fill in [(74,'Meta only','Learn to teach new interpreters.',GREEN),(355,'Meta + anchor','Also remain useful to the fixed competent interpreter.',YELLOW),(636,'Anchor only','Control for the added competence objective.',BLUE)]:card(x,140,250,230,title,body,fill)
d.text('Same starting G · same examples · same fresh learners',74,405,812,38,size=26)
d.text('Assess by examples seen; preserve every seed and fixed endpoint.',74,451,812,36,size=23,color=MUTED)

# %% Study 2: let visual symbols act as predicates
d.slide('Study 2: let visual symbols act as predicates',source='NLI-inspired architectural test. Predicates have learned meanings; factor labels do not enter training.')
d.math(r's_0(j)=0,\qquad s_\ell(j)=s_{\ell-1}(j)+\frac{h_\theta(v_j,e_{z_\ell})}{L\tau_D}',95,130,770,74,size=30)
d.math(r'\pi_\ell(j)=\operatorname{softmax}_j s_\ell(j)',180,230,600,58,size=31)
for i in range(4):
 x=90+i*215;d.box(x,338,175,61,GREEN if i==0 else BLUE);d.math(r'\pi_'+str(i),x+10,347,155,42,size=28)
 if i<3:d.line(x+175,367,x+215,367,arrow=True)
statement('A shared operation can contribute evidence across many goals.')

# %% Shared meaning is the controlled hypothesis
d.slide('Shared meaning is the controlled hypothesis',source='3 architectures × 3 independent seeds; same G/CNN initial tensors, data, noise and schedule. Parameter costs reported separately.')
card(74,135,250,230,'Whole message','Read all four symbols with one MLP.',GREEN)
card(355,135,250,230,'Shared predicates','A symbol uses the same dictionary entry in every slot.',YELLOW)
card(636,135,250,230,'Position-specific','The same symbol can mean different things in each slot.',BLUE)
statement('Shared and position-specific models start with identical functions.')

# %% Separate sharing from additive execution
d.slide('Separate sharing from additive execution',source='Additional3-seed control: same shared dictionary, initial tensors, parameter count and permutation invariance.',notes='Pooled control proposal preceded inspecting full outcomes. Its config was saved16seconds after the first whole-model final file appeared; no final metrics were consulted. Both bag interfaces have at most C(19,4)=3876multisets, versus16^4orderedcodes for whole/slot-specific.')
d.text('Add scores after the nonlinearity',74,137,812,42,size=28)
d.math(r'\frac{1}{L}\sum_{\ell=1}^{L}h_\theta(v,e_{z_\ell})',170,190,620,70,size=36)
d.text('Pool symbols before the nonlinearity',74,293,812,42,size=28)
d.math(r'h_\theta\!\left(v,\frac{1}{L}\sum_{\ell=1}^{L}e_{z_\ell}\right)',170,345,620,70,size=36)
statement('Both forget symbol order; only one adds predicate evidence.')

# %% Confirmation should change the images
d.slide('Confirmation should change the images',source='Independent bank registered before core outcomes; all12 fixed-final models evaluated on the same1,024 new images.')
d.text('Hold nuisance variation constant across categories.',74,135,812,42,size=28)
d.math(r'\text{same camera, light, background}\quad+\quad\text{different object factors}',95,205,770,70,size=26)
d.text('New render seeds · both target directions · all category pairs',74,320,812,65,size=28)
statement('This tests new images, not a new structural holdout family.')

# %% Study 3: what does a symbol actually mean?
d.slide('Study 3: what does a symbol actually mean?',source='Frozen NLI interpreter. Identify behaviour on calibration inputs, then challenge it with independent counterexamples.')
d.math(r'F_{z_\ell}:s_{\ell-1}\mapsto s_\ell',190,140,580,70,size=38)
card(74,257,250,155,'Identify','What input–output rule fits?',GREEN)
card(355,257,250,155,'Intervene','Which state information is necessary?',YELLOW)
card(636,257,250,155,'Compose','Does the behaviour survive reuse?',BLUE)
statement('A useful name is a hypothesis; counterexamples test its meaning.')

# %% Inference and execution can fail separately
d.slide('Inference and execution can fail separately',source='Oracle-supplied programs are diagnostic only. A usable method must infer its program from support examples alone.')
d.math(r'\exists z:\ D_\theta(x,z)=f(x)',130,140,700,65,size=36)
d.math(r'\not\Rightarrow\quad D_\theta(x,G_\phi(S))=f(x)',130,241,700,65,size=36)
d.text('A capable interpreter may still have a poor generator or search space.',74,365,812,80,size=29)

# Executed in build.py's deck namespace. Only completed saved results belong here.

# %% Additional controls and limitations
d.section(None,'Additional controls and limitations','Historical failures, independent controls, and boundaries of the claims.')

# %% The old “53s” trace hid the input
d.slide('The old “53s” trace hid the input',source='Exact historical programme/checkpoint replay; state differences ≤4.9×10⁻⁹. This is a soft searched programme, not the later hard-code model.',notes='Source: primitive-semantics-trace53-20261203-v1. Modal programme[0,0,85,506]. Slot3 skip coefficient0.0373851917684. Candidate is approximately delta53: largest other-value probability1.23e-9. Skip recurrence reconstructs saved new states exactly. There is no original-query bypass.')
d.math(r's_j\approx (1-\gamma)e_{53}+\gamma e_{x_j},\qquad \gamma=0.037385',90,132,780,77,size=33)
for y,label,values,fill in [(261,'Displayed state',[53,53,53,53,53,53],YELLOW),(361,'Input in the tail',[62,99,27,60,34,77],BLUE)]:
 d.text(label,74,y+12,245,60,size=26)
 for j,value in enumerate(values):
  x=330+j*90;d.box(x,y,76,66,fill);d.text(str(value),x+5,y+14,66,45,size=31,align='center')
statement('A nearly constant visible state can still preserve the whole list.',y=463)

# %% Swap the tail, transfer the answer
d.slide('Swap the tail, transfer the answer',source='1,024 fresh IID inputs; separately 1,024 inputs excluding53. Donor swaps preserve every modal value and peak probability.',notes='Native and synthetic skip mixtures:1007/1024IID,1024/1024no53. Tail transplant:647/1024donor lists,97.79%positions onIID;1024/1024donor lists onno53. AlloriginalIIDfailures retained. Argmax, uniform tail, zero skip and hard programme each0/1024recipient answers. The no53control removes vanishing-tail ambiguity; it is not the population result.')
d.vector(F/'slide-tail-data.pdf',74,123,812,310)
statement('Here the tail carries data. In the next model, it carries control.')

# %% A tiny tail changes a symbol’s meaning
d.slide('A tiny tail changes a symbol’s meaning',source='Frozen cold-generator 63k checkpoint; 256 independent calibration lists, 1,024 test lists per condition; one training seed.',notes='Source: runs/primitive-semantics-flag-20261203-v1. Prefix433 preserves every modal input value on these1024testlists. Residual mean mass0.006860881578177214; template dominant integer3 (categorical index4; index0padding). Root reconstructed all168condition scores from saved predictions.')
d.math(r'\operatorname{argmax}F_{84}(\operatorname{onehot}(x))= x+2\quad(\mathrm{mod}\ 100)',95,139,770,64,size=31)
d.box(90,240,780,106,YELLOW)
d.math(r'\operatorname{argmax}F_{84}\!\left((1-\epsilon)\operatorname{onehot}(x)+\epsilon e_3\right)=\operatorname{PairSwap}(x)',110,255,740,72,size=29)
d.text('ε ≈ 0.00686 at each position · argmax values unchanged',110,381,740,48,size=29,align='center')
statement('The probability tail carries control information.')

# %% One visible list, two different operations
d.slide('One visible list, two different operations',source='First held-out example, first 6 of 20 positions; same frozen interpreter and hard symbol84. Full arrays retained in flag audit.',notes='Input[84,13,72,37,1,80,...]. Hard state followed by84 increments2; fixedtag state followed by84 pair-swaps. The tag value is integer3, categorical index4. Nativeprefix433 produces the same displayed outputs. This is the firsttestrow, not a success-selected example.')
for y,label,values,fill in [(145,'Input / argmax state',[84,13,72,37,1,80],GREEN),(247,'Symbol 84 · hard state',[86,15,74,39,3,82],YELLOW),(349,'Symbol 84 · tagged state',[13,84,37,72,80,1],BLUE)]:
 d.text(label,74,y+12,245,64,size=25)
 for j,value in enumerate(values):
  x=330+j*90;d.box(x,y,76,66,fill);d.text(str(value),x+5,y+14,66,45,size=31,align='center')
d.text('The tag changes 0.686% of the mass, not the displayed input values.',74,450,812,48,size=25,bold=True)

# %% Erase, replace, and shuffle the tail
d.slide('Erase, replace, and shuffle the tail',source='All four suffixes: fixed value-3 injection gives 100% on 1,024 fresh lists. Equal-mass uniform softening gives 0%.',notes='Interventions calibrated from prefix state only, without suffix targets. Native prefix pair-swap is1023/1024; other three1024/1024. Hardening removes intended permutation; resulting arithmetic agreement100%. Labelled task forms are used for scoring, not calibration.')
d.vector(F/'slide-flag.pdf',74,123,812,319)
statement('The identity of the small probability mass matters.')

# %% A switch, not generic uncertainty
d.slide('A switch, not generic uncertainty',source='Frozen interpreter, fixed hard symbol84. Dose curve on the same 1,024 test inputs; ε chosen from separate calibration.')
d.vector(F/'new-flag-dose.pdf',130,117,700,326)
statement('Argmax traces hide the state that controls execution.')

# %% Does the displayed list describe the state?
d.slide('Does the displayed list describe the state?',source='An exact state abstraction must preserve distinctions that affect future execution. This is a diagnostic criterion, not a novelty claim.')
d.math(r'\alpha(s)=\operatorname{argmax}s',160,128,640,60,size=33)
d.text('For a symbol to operate on the displayed list alone:',74,216,812,42,size=27)
d.math(r"\alpha(s)=\alpha(s^\prime)\quad\Longrightarrow\quad\alpha(F_z(s))=\alpha(F_z(s^\prime))",92,282,776,69,size=31)
d.box(105,390,750,74,YELLOW)
d.text('The value-3 intervention is a counterexample.',122,410,716,48,size=29,align='center')

# %% Learned fragments really can compose
d.slide('Learned fragments really can compose',source='Two independently trained interpreters, same128probeinputs per orderedpair. H/T failures retained. Macro selection is oracle-labelled.',notes='Root independently rescored both matched-input banks. Original selected63k and independent fixed63k competent-pairsoft accuracy99.9717%/99.8441%; every-tokenhard65.5276%/57.9879%. Macro-boundary hardening99.9858%/99.8813%. Earlier original-probe bank99.9557% is retained separately. These are execution diagnostics, not support-only inference or universal continuation closure.')
d.vector(F/'slide-nli-composition-replication.pdf',74,118,812,328)
statement('Complete task programmes transfer better than isolated hard-state steps.')

# %% But the operation is not universally stable
d.slide('But the operation is not universally stable',source='Independent probe families; all 23 macros retained. This is input-distribution shift, separate from programme composition.')
d.vector(F/'new-input-shift.pdf',74,119,570,365)
d.text('Uniform inputs can hide context-dependent arithmetic.',665,159,225,140,size=29)
d.text('A reusable primitive needs counterexamples, not just a name.',665,340,225,132,size=25,color=MUTED)

# %% One extra mode explains much—but not all
d.slide('One extra mode explains much—but not all',source='Surrogates fitted to unlabelled neural I/O. 4,096 new hard programmes of lengths1–8 ×4 inputs; one frozen training seed.',notes='All-program IID fidelity81.4148%→96.3562% for one-mode→two-mode. Calibration coverage30/32transitions,3057/4096programmes; covered IID fidelity90.96%→99.29%. Binary two-mode10.63%, constants35.91%. These measure neural-surrogate agreement, not task correctness; unmodelled residual state remains.')
d.vector(F/'new-two-mode-fidelity.pdf',74,122,812,310)
statement('The control bit is useful; it is not a complete symbolic state.')

# %% Discretise at the right boundary
d.slide('Discretise at the right boundary',source='New macro(433,433) reverses both end blocks; absent from the training-inferred dictionary. Fixed held-out input probes.',notes='All47orderedpairs:79.7353%soft→91.4520%boundaryhard. Conditional43competentpairs:38373/44032=87.1480%→44012/44032=99.9546%; inside-HT projection1196/44032=2.7162%. HT,HT counted once. Binary accuracy is not rescued. Original trainingmacro controls have identical soft/boundary-hard predictions.')
d.vector(F/'new-boundary-repair.pdf',74,124,812,310)
statement('A projection can destroy a primitive—or make it reusable.')

# %% Temperature changes the execution protocol
d.slide('Temperature changes the execution protocol',source='Fixed weights, hard programme and suffix temperature; vary only the prefix output temperature. Not a training-collapse experiment.',notes='Source: primitive-semantics-temperature-20261203-v1. At every tested prefixtemperature, modalinputs are preserved. Fixedtag rescue1023/1024forP and1024/1024eachforR2/R4/R5, aggregate4095/4096; earlierflagbank4096/4096is a different inputseed. Do not round both to exact100%.')
d.vector(F/'new-prefix-temperature.pdf',74,120,812,310)
statement('Hardening erased a control signal; restoring that signal repairs output.')

# %% Search gains depend on the inference bias
d.slide('Search gains depend on the inference bias',source='One frozen interpreter. All11,200selected programmes audited through the original512-symbol forward. Gradient budgets differ; random phrases are sampled with replacement.',notes='Historical1000OOD:macro4beam29.93%vsrandom25.23%;macro8beam31.83%vsrandom30.07%;compiler8=51.07%. Independent200functions have27depth3/173depth4, unlike historical321/332/347atdepth2/3/4. Genericsearch fails there; compiler has explicit permutation+offset algebra. No query targets select candidates. Family-only permutation-plus-offset solver4200/4200; compiler results measure learned-library reachability, not a competitive algorithm. Expandedlibrary boundary reset gives no end-to-end gain; retained negative.')
d.vector(F/'slide-search-family.pdf',74,119,812,331)
d.text('A known-family solver gets 4,200 / 4,200 with no neural model.',74,462,812,36,size=23,bold=True)

# %% The edit family changed the conclusion
d.slide('The edit family changed the conclusion',source='3 frozen languages × 5 paired fresh interpreters; 36 directions; 2,304 held-out-context trials. One parent-generator seed.',notes='Source: runs/meta-structure-frozen-20261203-v1. Train-image/even-context fitted editors, held-out odd-context scoring. Meta32 symbol-map gain+4.84375pp, positive5/5pairedD; null-adjusted+6.07899pp. Shared-target-competence restriction retains gain. This does not establish general grammar or independent base-generator replication.')
d.vector(F/'slide-local-edits.pdf',74,125,812,305)
statement('Meta-32 improves local symbol maps, despite losing distinctions.')

# %% Structure and information are separate axes
d.slide('Structure and information are separate axes',source='Finite empirical 64-category distributions across the same image bank. These are language statistics, not decoder accuracies.')
d.vector(F/'slide-information.pdf',74,125,812,310)
statement('Simpler local edits need not mean a better language overall.')

# Matched direct comparison completed before the earlier long searches were interrupted.

# %% Continuous control: fitting is not OOD transfer
d.slide('Continuous control: fitting is not OOD transfer',source='Fixed 100k endpoints, one matched seed; same parameter count and initial tensors. Search comparison intentionally interrupted.',notes='Root independent NumPy reconstruction and hashes: docs/progress/evidence-audit.json. Categorical uses soft deterministic interface; continuous signed coefficients retain a scalar skip gate. Initial scaling/noise geometry differ by interface. Do not call categorical-hard vs continuous an otherwise identical inference operation.')
for x,title,a,b,fill in [(74,'Categorical (soft)','75.98% ID','12 / 30,000 OOD',YELLOW),(496,'Continuous','86.32% ID','2 / 30,000 OOD',BLUE)]:
 card(x,145,390,228,title,'',fill)
 d.text(a,x+15,222,360,60,size=40,align='center')
 d.text(b,x+15,309,360,42,size=27,align='center')
statement('Neither interface solves composition by direct inference here.')

# %% Annealing did not remove sampling noise
d.slide('Annealing did not remove sampling noise',source='Our recipe: non-affine logit LayerNorm, then Gumbel noise, then temperature division. Gumbel-max law: Jang etal2017.',notes='This normalisation was inherited from our cube recipe; do not attribute it to the NLI paper. At fixed logits/noise, positive temperature cannot change argmax. The training trajectory can still change because gradients depend on temperature.')
d.math(r'\tilde z=\operatorname{softmax}\!\left(\frac{u+\eta g}{\tau_G}\right)',125,135,710,72,size=36)
d.math(r'\arg\max\tilde z=\arg\max(u+\eta g)',125,255,710,67,size=34)
d.math(r'\Pr(\arg\max\tilde z=i)=\operatorname{softmax}(u/\eta)_i',100,365,760,64,size=30)
statement('Temperature controls relaxation; noise scale controls sampling.',y=457)

# %% Vocabulary size also changed the noise regime
d.slide('Vocabulary size also changed the noise regime',source='Exact upper bound for zero-mean logits with variance≤1. This bounds one-symbol agreement, not task accuracy.',notes='Cauchy–Schwarz gives maxlogit≤sqrt(V−1); Jensen bounds the sum of exponentials of remaining logits. Tight in zero-epsilonLayerNorm limit. Different sampled programmes can share semantics; no task-error bound follows. Related normalisation/confidence literature: Wei etal2022LogitNorm.')
d.math(r'p_{\max}\leq\left[1+(V-1)\exp\!\left(-\frac{V}{\eta\sqrt{V-1}}\right)\right]^{-1}',92,120,776,74,size=29)
d.vector(F/'new-normalised-gumbel-bound.pdf',140,216,680,224)
statement('At V=16 and unit noise, no symbol can exceed 80.58% reliability.')

# %% The confound is present in our checkpoints
d.slide('The confound is present in our checkpoints',source='Six frozen NLI checkpoints; identical 1,024 training specifications. Analytic Gumbel probabilities; no task-accuracy claim.',notes='Root audit: runs/nli-sampling-reliability-20261203-v1. Unitnoise all4modal agreement:warm512best73.18%,final88.34%;cold512best75.32%,final91.41%;warm16best11.04%,final22.51%. Generator hashes unchanged; LayerNorm assumptions checked. Noise-scale counterfactuals hold logits fixed; they do not show effects of retraining.')
d.vector(F/'new-sampling-reliability.pdf',74,126,812,308)
statement('A vocabulary ablation was also a sampling-reliability ablation.')

# %% Training with 16 is different from retaining 16
d.slide('Training with 16 is different from retaining 16',source='Exact hard-programme compaction plus the normalised-Gumbel bound. This diagnoses a comparison confound, not a retraining result.',notes='The original generator was trained with512normalisedlogits, although only16symbols remainedactive. Pruning unusedoutputrows preserves hardargmax and consumerlookup on the auditedcorpus, but training a16-logitgenerator changes the normalisation/noise geometry. This does not establish semantically larger vocabulary as necessary.')
card(74,145,390,222,'Large training vocabulary','512 normalised logits during learning.\n16 active symbols at deployment.',GREEN)
card(496,145,390,222,'Small training vocabulary','16 normalised logits throughout learning.\nA different attainable sampling margin.',YELLOW)
statement('A small executable library need not require a small training channel.')

# %% From list operations to visual predicates
d.section(3,'From list operations to visual predicates','Shared execution is an empirical hypothesis, not a guarantee of composition.')

# %% Shared predicates did not improve hard accuracy
d.slide('Shared predicates did not improve hard accuracy',source='4 architectures ×3 independent seeds, fixed24k updates; matched data/initial components. New images are not a new structural holdout.',notes='All12 terminal endpoints and all18includingSTE independently rescored by root. New-bank hard mean:whole94.10%,shared82.59%,slot-specific94.31%,pooled64.93%with failedseed2retained. Sharedsoft93.08%. OldOODis exposeddevelopment; slot-specificmean76.92%vswhole67.90%is only3seeds and one negativepairedcontrast. No confirmatoryOODclaim.')
d.vector(F/'slide-visual-primary.pdf',74,127,812,305)
statement('The shared model’s soft competence does not survive argmax.')

# %% Four slots often repeat one symbol
d.slide('Four slots often repeat one symbol',source='512 equal-weight independently rendered goal images; all3 generator seeds shown. Counts refer to IDs, not assigned human meanings.',notes='Shared all-four-identical74–85%,mean distinctIDs1.16–1.28, messageentropy4.23–4.50bits. Whole distinctIDs3.45–3.70. EqualIDdoes not imply equalmeaning acrossposition-specificdictionaries. Repetition is observed; symmetry/noise as its trainingcause remains a hypothesis. Sharedsoft slotJS.0225–.0477bits, farbelowwhole.834–.920.')
d.vector(F/'slide-visual-repetition.pdf',74,126,812,311)
statement('Available code capacity is not the capacity the model uses.')

# %% Part of the loss cannot be fixed by a new D
d.slide('Part of the loss cannot be fixed by a new D',source='Shared models on original ID boards; empirical same-board hard-code oracle bound. Means and all3seeds.',notes='Sharedsoft95.23%,nativebaghardceiling87.81%,observedhard84.91%; at least7.42ppof10.32ppsoft-hardgap is unavoidable for a deterministichard-codeinterpreter on thisfiniteinputdistribution. Newbankceiling97.50%versushard82.59%leavesmore residualroom; ceiling is not a guaranteedachievableaccuracy.')
d.vector(F/'slide-visual-floor.pdf',74,124,812,305)
statement('Hardening has merged distinctions that soft messages retained.')

# %% Soft amplitudes still carry useful information
d.slide('Soft amplitudes still carry useful information',source='Frozen models; 1,024 new boards,8paired noise draws. All3seeds; category-cluster uncertainty retained. No training updates.',notes='Prospective hypothesis that noisyhard rescuesrepeatedMAPmessages failed: sharednoisyhard−MAP−4.33to−5.58ppoverall and−2.31to−2.92pponrepeatedmessages. Noisysoft88.86%mean is betterthanMAPhard82.26%mean; noisyhardisworse. This diagnoses deploymentchannels, not the cause oftrainingrepetition. Allfourconditions shareexactqueries/checkpoints.')
d.vector(F/'slide-visual-noise.pdf',74,127,812,310)
statement('Sampling hard symbols did not recover the soft model’s performance.')

# %% Hard-forward training repairs only part of the gap
d.slide('Hard-forward training repairs only part of the gap',source='Adaptive6-run follow-up: same initial tensors, data, noise and schedules; exact one-hot forward, relaxed backward. All seeds retained.',notes='Sharednewbankhardgains+5.03,+3.33,+4.83ppoverrelaxedtraining; stillbelowwhole-messagecontrol. OldOODeffectschange sign. The pooledseed2failureisretainedinrelaxedmean; STErecoveryofthatseedisnotconsistentOODimprovement. A234-checkpointaudit verifies sampler/RNGstates andAdamcounts acrossall18models.')
d.vector(F/'slide-visual-hard-training.pdf',74,127,812,310)
statement('A smaller deployment gap is not yet better OOD generalisation.')

# %% Perfect agreement can hide a collapsed language
d.slide('Perfect agreement can hide a collapsed language',source='Retained pooled seed2 failure; guarded audit of2,752 permitted original +512newcandidate images. One failed seed, not a universal claim.',notes='Onehardcode, identicalcandidatefeaturevectors, thirdReLUallzero. Fixed-overwritecodeequality100%; taskaccuracy14.29%oldID,14.26%newbank. Failurebegan beforeReLUdeath, so deadperception is a terminalmechanism, not a proveninitialcause. Priorancillarysealed-pixelinferenceexposure was disclosed; guardedreruns reproduceallreportedmetrics.')
card(74,148,390,214,'Code equality','',YELLOW)
card(496,148,390,214,'Selection accuracy','',BLUE)
d.text('100%',94,236,350,76,size=58,align='center')
d.text('14.29%',516,236,350,76,size=58,align='center')
d.text('One code. Identical candidate features.',74,403,812,45,size=29)
statement('Consistency must be assessed alongside retained information and competence.',y=456)

# %% A tiny symbolic basis spans this benchmark
d.slide('A tiny symbolic basis spans this benchmark',source='Exact permutation-group calculation on fitted canonical functions; fixed list length20. This is algebraic expressivity, not a neural execution guarantee.',notes='Among subsets ofR1,V,P,E, unique smallestfullS20generator subsetisR1andE. Eorderszero-basedevenpositionsbeforeoddpositions. AddingglobalincrementI1generatesS20×C100withunrestrictedwordlength. No claimofshort/minimalprogrammes, minimalamongallpossiblecompositebases, or universallycorrectneuralcomposition. SymPywordexpansionwasinterruptedandretained.')
d.math(r'\langle R_1,E\rangle=S_{20}',165,136,630,75,size=38)
d.math(r'\langle R_1,E,I_1\rangle=S_{20}\times C_{100}',120,260,720,75,size=34)
d.text('Rotate one position · even positions first · increment one',74,383,812,45,size=27)
statement('This algebra does not guarantee reliable neural execution.')

# %% What would make this a paper?
d.slide('What would make this a paper?',source='Research judgement from completed controls; no claim of learned grammar or a successful new meta-learning method.',notes='Strongest lead: a mechanistic paper on discrete programmes with continuous execution protocols and finite boundary discovery. A convincing broader submission needs additional task families, more independent training seeds and prespecified unseen-continuation tests against causal-abstraction/library baselines. Meta-learning supplies an informative negative control; visual channel repair separates competence from semantics. These are next scientific requirements, not completed or launched experiments.')
for y,a,b in [(130,'Lead with mechanisms','Two seeds; causal state edits; executable phrase boundaries.'),(245,'Keep the negative controls','Lossless meta-recoding and simple visual symbol edits fail.'),(360,'Confirm beyond this setting','New task families, unseen continuations, independent seeds.')]:
 d.text(a,74,y,265,70,size=27,bold=True);d.text(b,370,y,515,90,size=27)

# %% The question we are trying to answer
d.slide('The question we are trying to answer',source='Full evidence, figures and reproducible presentation source: docs/progress/')
d.text('Can G and D learn components whose behaviour survives…',74,135,812,70,size=31)
for x,label,fill in [(74,'Recombination',GREEN),(355,'A new interpreter',YELLOW),(636,'Causal edits',BLUE)]:
 d.box(x,276,250,95,fill);d.text(label,x+12,304,226,50,size=27,align='center')
d.math(r'\text{Good prediction}\quad\longrightarrow\quad\text{transferable computation}',100,420,760,55,size=29)

# %% The next task must require a programme
d.slide('The next task must require a programme',source='Unlaunched proposal: generate functional examples, with source programmes retained only by the evaluator.',notes='The present visual task describes one object; it cannot establish learned branching or loops. A next benchmark would give positive/negative or input/output set examples to G, query scenes with varying numbers of objects to D, and hold out operator recombinations/nesting. Compare same-information interfaces and fresh consumers. AND/OR/NOT in the data generator are not evidence the neural architecture learned a grammar; interventions and held-out execution must establish the claim.')
d.math(r'S=\{(x_i,f(x_i))\}_{i=1}^{m},\qquad z=G_\phi(S)',100,120,760,65,size=33)
d.box(105,235,750,91,GREEN)
d.math(r'f(x)=\operatorname{red}(x)\cap\left(\operatorname{large}(x)\cup\operatorname{cube}(x)\right)',125,248,710,65,size=29)
d.text('Hold out combinations, nesting, and the number of objects.',74,370,812,55,size=28)
statement('Then test whether the same component survives a causal edit.')

# %% The evidence has explicit boundaries
d.slide('The evidence has explicit boundaries',source='All failures and censored work remain in the run ledgers. New render seeds are not a new task family.',notes='Historical evaluations were reused as development data. Ancillary visual analysis transiently encoded448sealedgoal and448sealedcandidateimages before a guard repair; no sealedrows entered fitting, optimisation, selection or taskmetrics. Corrected diagnostics exclude them before encoding and reproduce reported metrics. Superseded Torch2.7 meta jobs are retained separately; corrected comparisons useTorch2.9.1. Nested interpreter seeds are not independent generator seeds. These disclosures belong in a paper methods/limitations section.')
for y,a,b in [(130,'Task scope','Fixed-length list algebra and visual object selection.'),(245,'Replication','Independent generators are the unit of language replication.'),(360,'Held-out evidence','New images and reused development tasks have different roles.')]:
 d.text(a,74,y,240,65,size=28,bold=True);d.text(b,350,y,535,92,size=27)

# %% The same task gets a different factorisation
d.slide('The same task gets a different factorisation',source='Two 4×512 models, both with16 active symbols. Original selected63k versus independent fixed63k; hard-programme ID90.92% /91.00%.',notes='Training-only modal programmes are named using evaluator labels for this diagnostic; labels never train G or D. Skip tokens are omitted for readability. Original full assessment27,275/30,000 versus independent27,300/30,000; both directOOD2/30,000. Root independently reconstructed the full saved predictions. Symbol IDs have no shared meaning across models.')
for text,x,w in [('Task',74,245),('Original model',365,230),('Independent model',650,235)]:d.text(text,x,135,w,40,size=26,bold=True)
for y,name,a,b in [(212,'Increment 5','[56]','[31, 31]'),(290,'Rotate left 2','[433, 56]','[144]'),(368,'Swap adjacent pairs','[433, 84]','[84]')]:
 d.text(name,74,y,275,55,size=26);d.text(a,365,y,230,55,size=29);d.text(b,650,y,235,55,size=29)
statement('Similar task competence does not identify a unique primitive library.')

# %% Another seed learns a soft arithmetic step
d.slide('Another seed learns a soft arithmetic step',source='Fresh1,024 IID inputs; arithmetic modulo100. Native31,31:1,021 correct; intermediate argmax:0. The original value-3 flag did not replicate.',notes='The first31 places99.99915% mean mass on offsets+2/+3. Fixed equal mixture followed by31 gives1,024/1,024; its target probability99.919%, versus50% for an analytic linear binomial blur. Both have correct finalargmax. Equal-mixture intervention generally changes prefixargmax; native-versus-hard supplies the equal-argmax counterexample. Shifted failures remain: nativebinary0/256; equalmixture250/256; nativeconstants35/100, equalmixture82/100. No claim of exotic control or a universal fractional operator.')
d.math(r'F_{31}(x)_j\approx p_j\,\delta_{x_j+2}+(1-p_j)\,\delta_{x_j+3}',92,135,776,70,size=32)
d.math(r'\tilde{s}_j=\frac{1}{2}\delta_{x_j+2}+\frac{1}{2}\delta_{x_j+3},\qquad F_{31}(\tilde{s})_j\approx\delta_{x_j+5}',92,245,776,75,size=30)
for x,title,value,fill in [(74,'Native intermediate','1,021 / 1,024',BLUE),(496,'Hard intermediate','0 / 1,024',YELLOW)]:
 d.box(x,355,390,83,fill);d.text(title,x+15,363,360,28,size=21,align='center');d.text(value,x+15,397,360,37,size=31,align='center')
statement('A simple blur also gets the final argmax right.',y=458)

# %% Can we discover the phrase boundaries?
d.slide('Can we discover the phrase boundaries?',source='Unlabelled training-code substrings; fixed99% calibration rule; all accepted/rejected candidates tested on fresh inputs. Finite continuation family.',notes='Candidates26/30 and continuations26/23 across the two models.256calibrationinputs,1,024heldout. Mean exact-list continuation agreement≥99% defines acceptance; worst-continuation scores retained. Dictionaries20/16 entries cover10,000/10,000 and8,695/10,000 sampledtrainingcodes. Seed1[31,31]fails:98.709%calibration,98.960%heldout,worst84.473%; no threshold tuning. Every covered segmented programme preserves outputs; nontrivial boundary cases4,096/5,120. Not a minimal dictionary, universal closure, or grammar proof.')
d.math(r'a(c)=\Pr_{x,u}\!\left[H(F_u(F_c(x)))=H(F_u(H(F_c(x))))\right]',80,127,800,70,size=28)
for x,title,value,fill in [(74,'Original: code coverage','100%',GREEN),(496,'Independent: code coverage','86.95%',YELLOW)]:
 d.box(x,260,390,150,fill);d.text(title,x+15,277,360,40,size=25,align='center');d.text(value,x+15,333,360,62,size=49,align='center')
statement('The arithmetic phrase [31, 31] fails the fixed rule.',y=451)

# %% Faster early learning can cost later accuracy
d.slide('Faster early learning can cost later accuracy',source='Two independently trained parents; fixed128 outer updates; three paired fresh D per endpoint. All training/assessment inner batches16.',notes='Root audits all45primary/randomcontrol cells and1,215partition metrics. Meta-only early32 bidirectional gain:parent0meanoverouterseeds+10.537pp,parent1+2.606pp. Latebidirectional−2.468/−8.482pp. Every paired early accuracy/NLL contrast favours meta; every late accuracy contrast opposes it. Anchor preserves information and finalID, but no replicated free early gain. Parent0lambda0.974/1.963,parent1lambda76.09 from the same training-gradient rule. Fullhigher-order unroll uses a hard-forward surrogate, not an exact derivative of a discrete objective.')
d.vector(F/'slide-meta-tradeoff.pdf',74,119,812,327)
statement('The competence anchor preserves accuracy; its early benefit varies.')

# %% Preserve information; change the code
d.slide('Preserve information; change the code',source='One fixed label-free bijection over all256 four-slot/four-symbol messages, reused across both parent draws. D is retrained from scratch.',notes='This transformation preserves the whole code partition exactly, including all empirical collisions and conditional entropy. It can change slot geometry and the induction problem for a fixed decoder. The control is not an unfamiliar message fed to a frozen D. Within-slot symbol renaming can be absorbed by permuting D input-weight columns; the actual CNN/scorer and all neural gradients pass the naming-symmetry guard. One whole-message permutation is not a distribution over permutations.')
d.math(r"z'=\pi(z),\qquad\pi:\mathcal{A}^L\leftrightarrow\mathcal{A}^L",110,135,740,65,size=34)
d.math(r'I(C;\pi(Z))=I(C;Z)',120,250,720,65,size=34)
d.math(r'H(Y\mid X,\pi(Z))=H(Y\mid X,Z)',95,345,770,65,size=33)
statement('Any performance difference must survive these information controls.')

# %% ID and OOD respond differently to recoding
d.slide('ID and OOD respond differently to recoding',source='Three paired fresh interpreters per language;16,384updates ×batch16. Same one permutation for both parents; exposed OOD distribution.',notes='Original-language finalID recodingchanges+0.034pp(parent0)/−0.252pp(parent1); finalOOD−40.20/−17.71pp. All information/collision floors unchanged. The fixed decoder architecture can relearn ID while losing useful generalisation structure. This does not establish performance for all bijections or prove a unique geometric mechanism. Within-slot relabelling is a separate architectural symmetry.')
d.vector(F/'slide-meta-lossless.pdf',74,120,812,325)
statement('The organisation of a message matters beyond the information it contains.')

# %% Relabelling also changes early acquisition
d.slide('Relabelling also changes early acquisition',source='Three paired fresh interpreters per curve; original and meta outerseed0; exact information preservation, fixed32-update objective.',notes='Recoding hurts earlymeta acquisition in allsix paired D acrossbothparents. But meta-specific interaction is not uniform: originalmeta advantage10.82→0.48pp inparent0,2.61→2.03pp inparent1. Do not infer that one geometry explanation accounts for everymeta gain. Fullcurves, data and all paired contrasts retained.')
d.vector(F/'slide-meta-early-recoding.pdf',74,120,812,325)
statement('The meta-specific interaction differs between the two parents.')

# %% Information loss has two sources
d.slide('Information loss has two sources',source='Equal-weight64-category render bank, eight goal views/category. Exact empirical entropy identity; root independently reconstructed all quantities.',notes='Category-information loss can combine reduced messageentropy with increased viewvariability. Parent1meta loss1.254bits splits0.585 lowerH(Z) plus0.669 higherH(Z|C). Increased variability is not universal: parent0outerseed1 has a small decrease in within-categoryentropy. Category recovery fromcodealone is not selectionaccuracy, because D also sees the queryboard.')
d.math(r'I(C;Z)=H(Z)-H(Z\mid C)',130,113,700,50,size=32)
d.vector(F/'new-information-loss-decomposition.pdf',74,193,812,269)

# %% Lower NLL can coexist with lower accuracy
d.slide('Lower NLL can coexist with lower accuracy',source='Independent parent1; three fresh interpreters at16,384updates; identical bidirectional boards. All outcomes retained.',notes='Mean bidirectionalNLL original1.52934 versusmeta0.34384 despite95.68%→87.20%accuracy. The top1%records account for58.48%versus25.62%ofloss. Saved targetprobabilities show catastrophic true-target tails in the original D, concentrated in shiftedpairgroups; winning-class probabilities were not saved, so this is not an ECE/max-confidence claim. IDNLL worsens instead0.01726→0.22151. Aggregates depend on which distribution and metric is used.')
for text,x,w in [('Metric',74,365),('Original',485,165),('Meta',700,165)]:d.text(text,x,132,w,40,size=28,bold=True)
for y,name,a,b in [(213,'Exact selection accuracy','95.68%','87.20%'),(294,'Mean NLL','1.529','0.344'),(375,'Loss from worst 1% of records','58.48%','25.62%')]:
 d.text(name,74,y,395,60,size=24);d.text(a,485,y,165,50,size=28);d.text(b,700,y,165,50,size=28)
statement('A few extremely unlikely true targets can dominate mean loss.')

# %% Repetition sharpens one predicate
d.slide('Repetition sharpens one predicate',source='Predetermined first-query trace: shared modelseed0, hardprogramme[2,2,2,2]. Its selection is correct; this is one illustrative example.',notes='Targetprobability14.3→84.1→99.0→99.93→99.995%. Sharedexecution averagesfouridentical potentials, so its finalscoreequalsone copy at fullstrength. Intermediate rows sharpen the same ranking; they do not demonstrate fourdifferentattributeconstraints or a learnedloop. Record/seed were fixed before outcomes.')
d.vector(F/'new-fixed-execution-trace.pdf',74,119,812,326)
statement('Four execution steps need not mean four different constraints.')

# %% A fresh interpreter does not remove the deficit
d.slide('A fresh interpreter does not remove the deficit',source='All36 fixed fresh-interpreter endpoints:4architectures×3G×3D. Hard frozenG; fresh CNN, scorer and Adam;8,192updates×128.',notes='Root independently rescored576endpoint and576learning-curve metrics against manifests. Finalnew-rendermeans whole93.760%,slot-specific93.717%,shared83.998%,pooled65.400%; failedpooledGseed2retained. Three Gseeds are the replication units, with three D averaged within each. FreshD always uses the same whole-message architecture; resident/fresh budgets differ, so no compute-matched benefit claim. Two chance-levelpooledoldIDcells exceed the idealcodeceiling by1/2rows due to documentednear-tie numericalargmax variation; primaryscoresremainunaltered.')
d.vector(F/'slide-visual-fresh.pdf',74,121,812,320)
statement('Changing the reader cannot restore information the message lost.')

# %% Transfer can help one context and hurt another
d.slide('Transfer can help one context and hurt another',source='Shared language; independent render bank; evaluator-only category groups. Each fresh point averages3D;3independentGseeds.',notes='Shared new-bank overallresident82.59→fresh84.00 hides an ID-target increase84.516→87.266 and OOD-target decrease69.982→60.494. This is a descriptive paired endpoint comparison, not a compute-matched continuation. Everycategory/trial is retained. The oldID fresh score87.693% nearly reaches its87.809%hard-code oracleceiling. New-renderceiling97.50% remains well above84.00%, so codecollisions alone do not explain all transferfailure.')
d.vector(F/'slide-visual-fresh-context.pdf',74,125,812,318)
statement('The overall mean hides a worse result on held-out targets.')

# %% What is the unit of abstraction?
d.slide('What is the unit of abstraction?',source='Synthesis of measured interventions, not a claim that both domains learn the same semantics.',notes='A token label, whole message, phrase and interpreter state are different candidate abstractions. In NLI, causal state interventions and finite phrase-boundary tests identify where the argmax-list representation preserves future outputs. In shape selection, coordinate renaming is a decoder parameter symmetry whereas whole-message recoding changes acquisition despite identical information. These are different tests of an operational interface, not proof of a unified grammar.')
card(74,135,390,210,'Execution: a phrase','Which boundary preserves future behaviour?',BLUE)
card(496,135,390,210,'Acquisition: a message','Which organisation transfers to a new interpreter?',GREEN)
d.math(r'H\!\left(F_u(F_c(x))\right)\approx H\!\left(F_u(H(F_c(x)))\right)',92,355,776,65,size=28)
statement('Choose the unit by its behaviour under intervention.')

# %% Prior work already establishes the broad ideas
d.slide('Prior work already establishes the broad ideas',source='Primary links and detailed scope: docs/progress/references.json. These precedents narrow the novelty claim.',notes='Li & Bowling2019; Kharitonov & Baroni2020 arXiv2004.03420§4.1/4.2; Galke,Ram&Raviv2024NatureCommunications; Mena etal2018Gumbel-Sinkhorn. Do not claim first teachability optimisation, first lossless language recoding or first differentiable assignment method.')
for y,title,body in [(125,'Learning from a new listener','Li & Bowling, 2019; Galke et al., 2024'),(235,'Lossless recoding and learner bias','Kharitonov & Baroni, 2020, §4'),(345,'Learning a permutation','Mena et al., 2018: Gumbel–Sinkhorn')]:
 d.text(title,74,y,812,43,size=28,bold=True);d.text(body,74,y+45,812,45,size=24,color=MUTED)

# %% Causal interpretation has its own precedents
d.slide('Causal interpretation has its own precedents',source='Geiger etal2021/2022; Bošnjak/Gaunt etal2017; DreamCoder/Stitch. Links in references.json.',notes='Interchange interventions/causal abstraction and differentiable interpreter state discretisation are established. Gaunt etal2017jointly induces source controllers and shared neural functions; DreamCoder/Stitch induce reusable libraries from supplied executable languages. Our potential contribution is the particular learned execution protocols, their independent-seed limits and a finite boundary diagnostic; no claim to invent causal patching, discretisation or library learning.')
for y,title,body in [(125,'Interchange interventions','Geiger et al.: causal abstraction and its training'),(235,'Discrete execution states','Differentiable Forth: supplied sketches and memory'),(345,'Reusable programme libraries','Neural libraries; DreamCoder / Stitch abstractions')]:
 d.text(title,74,y,812,43,size=28,bold=True);d.text(body,74,y+45,812,45,size=24,color=MUTED)

# %% Noise is a mechanism, not a universal explanation
d.slide('Noise is a mechanism, not a universal explanation',source='Jang etal2017; Wei etal2022; Vital etal2025; Klamra etal2025. Primary links in references.json.',notes='The Gumbel categorical sampling law and confidence effects of logit normalisation are established. Emergent-communication noise studies report different redundancy/composition effects by channel and task. Our frozen-logit bound is not a task-accuracy bound; only paired training interventions identify effects of the changed recipe. Old cube straight-through training had no Gumbel noise, so this mechanism cannot explain all historical visual failures.')
d.math(r'\arg\max_i\frac{\ell_i+\eta g_i}{\tau}=\arg\max_i(\ell_i+\eta g_i)',100,133,760,70,size=32)
d.text('Relaxation temperature and sampling noise are different controls.',74,255,812,70,size=29)
d.text('Prior noisy-language results depend on the channel and task.',74,367,812,70,size=27,color=MUTED)

# %% Learning the recoding did not preserve OOD
d.slide('Learning the recoding did not preserve OOD',source='Adaptive follow-up: frozenG, exact256-message bijection in every forward;128meta updates;2parents×3freshD. All fixed endpoints.',notes='Hungarian assignments enforce exact hard bijections; Sinkhorn is only the surrogate derivative.65,536optimisationparameters deploy as a256-entry lookup. Same initialD, sampler and32-update objective as the primary meta study. Root independently audits486comparative partition metrics and finite-information invariance. Earlybidirectional changes+0.72/−1.35pp; totalearlyNLL is slightly worse for bothparents. FinalID changes−0.21/+0.12pp; finalOOD−27.41/−9.34pp, all6pairednegative. This fixed intervention did not establish a useful new method. The negative result does not rule out other information-preserving objectives or optimisers.')
d.math(r'\min_{\pi\ {\rm bijective}}\;\mathbb{E}_{\theta_0}\,\mathcal{L}_{\rm query}\!\left(D_{\theta_{32}},\pi\circ G_\phi\right)',100,100,760,45,size=29)
d.vector(F/'slide-meta-learned-recoding.pdf',74,150,812,295)
statement('Information was preserved; final OOD fell for every paired learner.')

# %% Removing noise repairs hard visual competence
d.slide('Removing noise repairs hard visual competence',source='Adaptive paired intervention: unit→zero generator noise; hard-forward training, fixed24k,3seeds per architecture. All other recipe settings matched.',notes='All6zero-noise and6unit-noise endpoint arrays independently audited. Initialweights, dataorder, consumednoise draws, temperature schedules and budgets match;78saved RNG/sampler pairs checked by agent. SharedhardID89.612→99.971%, new-render86.993→96.665%, oldOOD67.676→67.611%. Pooled shows the same competence repair without consistent OODgain. Whole/slot-specific zero-noise controls were not trained, so no architecture-superiority claim. This identifies an effect of noise within the LayerNorm recipe, not a causal proof that the normalisation bound alone explains it. Original cubeSTE had noGumbel.')
d.vector(F/'slide-visual-noise-training.pdf',74,121,812,320)
statement('The improvement is clear on ID; semantic OOD remains unresolved.')

# %% More information with fewer active symbols
d.slide('More information with fewer active symbols',source='Same512 new-bank goals,64 equally weighted categories; plug-in information over unordered messages, matching shared/pooled permutation invariance.',notes='Sharednoise1→0 reducesall-identicalmessages71.549→11.263%; mean distinctsymbols1.285→2.217; empiricalcategory–bagMI4.334→5.814bits. ObservedactiveIDs drop13–15→10–11 acrossseeds at fixednominalV16; this is neither a minimum dictionary nor a whole-corpus census. Individualmessages use more distinct symbols despite fewer IDs globally. Categoryinformation is descriptive and computed with evaluatorlabels only. Repetitionmay be robust to noise, but no error-correcting-code mechanism was proved.')
d.vector(F/'slide-visual-noise-information.pdf',74,121,812,320)
statement('Shared: 13–15 observed IDs → 10–11, with richer messages.')

# %% High accuracy, weak symbol substitutions
d.slide('High accuracy, weak symbol substitutions',source='Zero-noise endpoints; fixed A→B replacement fitted on training-only contexts, tested on2,304held-out-context edits; all3seeds and controls.',notes='Onecontext-independent symbol replacement is selected separately for each semanticfactorchange by bagcodeagreement on evenparityIDcontexts. Alloddcontextsaretested,includingOODtouch. Root independently rescored bothfitcriteria and allgroups for all6models. Sharedreplacement5.599/7.422/2.734% vsrandom3.277/4.488/2.956%; true-target-code execution remains high. Fixedoverwrite is also weak. These results reject a simple interchangeable-symbol account; they do not exclude richer multi-symbol/context-dependent editors or prove no latent structure.')
d.vector(F/'slide-visual-noise-edits.pdf',74,121,812,320)
statement('Competence improved; simple semantic substitution is still weak.')

# %% Lossless recoding: the complete NLL curves
d.slide('Lossless recoding: the complete NLL curves',source='All fixed ages and3pairedD per parent. Same empirical conditional-entropy floor under identity, random and learned bijections.',notes='TotalNLL and classificationaccuracy answer different questions. The learnedmap gives no consistent32-update NLLimprovement overidentity. LaterNLL comparisons also depend on confidence in rareerrors; allcurves and theirinitialvalues are retained. Nothing is selected by lateOODperformance.')
d.vector(F/'slide-meta-learned-nll.pdf',74,125,812,318)
statement('Report the full curves alongside endpoint accuracy.')
