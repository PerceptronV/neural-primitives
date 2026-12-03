# Executed in build.py's deck namespace. Only completed saved results belong here.
d.section(3,'What the new tests reveal','Causal mechanisms and structural changes; their limits are part of the result.')

d.slide('The old “53s” trace hid the input',source='Exact historical programme/checkpoint replay; state differences ≤4.9×10⁻⁹. This is a soft searched programme, not the later hard-code model.',notes='Source: primitive-semantics-trace53-20261203-v1. Modal programme[0,0,85,506]. Slot3 skip coefficient0.0373851917684. Candidate is approximately delta53: largest other-value probability1.23e-9. Skip recurrence reconstructs saved new states exactly. There is no original-query bypass.')
d.math(r's_j\approx (1-\gamma)e_{53}+\gamma e_{x_j},\qquad \gamma=0.037385',90,132,780,77,size=33)
for y,label,values,fill in [(261,'Displayed state',[53,53,53,53,53,53],YELLOW),(361,'Input in the tail',[62,99,27,60,34,77],BLUE)]:
 d.text(label,74,y+12,245,60,size=26)
 for j,value in enumerate(values):
  x=330+j*90;d.box(x,y,76,66,fill);d.text(str(value),x+5,y+14,66,45,size=31,align='center')
statement('A nearly constant visible state can still preserve the whole list.',y=463)

d.slide('Swap the tail, transfer the answer',source='1,024 fresh IID inputs; separately 1,024 inputs excluding53. Donor swaps preserve every modal value and peak probability.',notes='Native and synthetic skip mixtures:1007/1024IID,1024/1024no53. Tail transplant:647/1024donor lists,97.79%positions onIID;1024/1024donor lists onno53. AlloriginalIIDfailures retained. Argmax, uniform tail, zero skip and hard programme each0/1024recipient answers. The no53control removes vanishing-tail ambiguity; it is not the population result.')
d.vector(F/'slide-tail-data.pdf',74,123,812,310)
statement('Here the tail carries data. In the next model, it carries control.')

d.slide('A tiny tail changes a symbol’s meaning',source='Frozen cold-generator 63k checkpoint; 256 independent calibration lists, 1,024 test lists per condition; one training seed.',notes='Source: runs/primitive-semantics-flag-20261203-v1. Prefix433 preserves every modal input value on these1024testlists. Residual mean mass0.006860881578177214; template dominant integer3 (categorical index4; index0padding). Root reconstructed all168condition scores from saved predictions.')
d.math(r'\operatorname{argmax}F_{84}(\operatorname{onehot}(x))= x+2\quad(\mathrm{mod}\ 100)',95,139,770,64,size=31)
d.box(90,240,780,106,YELLOW)
d.math(r'\operatorname{argmax}F_{84}\!\left((1-\epsilon)\operatorname{onehot}(x)+\epsilon e_3\right)=\operatorname{PairSwap}(x)',110,255,740,72,size=29)
d.text('ε ≈ 0.00686 at each position · argmax values unchanged',110,381,740,48,size=29,align='center')
statement('The probability tail carries control information.')

d.slide('One visible list, two different operations',source='First held-out example, first 6 of 20 positions; same frozen interpreter and hard symbol84. Full arrays retained in flag audit.',notes='Input[84,13,72,37,1,80,...]. Hard state followed by84 increments2; fixedtag state followed by84 pair-swaps. The tag value is integer3, categorical index4. Nativeprefix433 produces the same displayed outputs. This is the firsttestrow, not a success-selected example.')
for y,label,values,fill in [(145,'Input / argmax state',[84,13,72,37,1,80],GREEN),(247,'Symbol 84 · hard state',[86,15,74,39,3,82],YELLOW),(349,'Symbol 84 · tagged state',[13,84,37,72,80,1],BLUE)]:
 d.text(label,74,y+12,245,64,size=25)
 for j,value in enumerate(values):
  x=330+j*90;d.box(x,y,76,66,fill);d.text(str(value),x+5,y+14,66,45,size=31,align='center')
d.text('The tag changes 0.686% of the mass, not the displayed input values.',74,450,812,48,size=25,bold=True)

d.slide('Erase, replace, and shuffle the tail',source='All four suffixes: fixed value-3 injection gives 100% on 1,024 fresh lists. Equal-mass uniform softening gives 0%.',notes='Interventions calibrated from prefix state only, without suffix targets. Native prefix pair-swap is1023/1024; other three1024/1024. Hardening removes intended permutation; resulting arithmetic agreement100%. Labelled task forms are used for scoring, not calibration.')
d.vector(F/'slide-flag.pdf',74,123,812,319)
statement('The identity of the small probability mass matters.')

d.slide('A switch, not generic uncertainty',source='Frozen interpreter, fixed hard symbol84. Dose curve on the same 1,024 test inputs; ε chosen from separate calibration.')
d.vector(F/'new-flag-dose.pdf',130,117,700,326)
statement('Argmax traces hide the state that controls execution.')

d.slide('Does the displayed list describe the state?',source='An exact state abstraction must preserve distinctions that affect future execution. This is a diagnostic criterion, not a novelty claim.')
d.math(r'\alpha(s)=\operatorname{argmax}s',160,128,640,60,size=33)
d.text('For a symbol to operate on the displayed list alone:',74,216,812,42,size=27)
d.math(r"\alpha(s)=\alpha(s^\prime)\quad\Longrightarrow\quad\alpha(F_z(s))=\alpha(F_z(s^\prime))",92,282,776,69,size=31)
d.box(105,390,750,74,YELLOW)
d.text('The value-3 intervention is a counterexample.',122,410,716,48,size=29,align='center')

d.slide('Learned fragments really can compose',source='All 23 training-task macros retained. Headline conditional on 21 individually competent macros: 441 ordered pairs ×128 fresh inputs.',notes='Source: runs/primitive-semantics-20261203-v1 and primitive-semantics-figures-20261203-v1/audit.json. 56,423/56,448 correct for competent pairs; boundary-hard predictions identical to soft. Every-token hardening65.53%. H and T learned identity and fail; all 529pairs are visible. Oracle-selected composition is not support-only programme inference.')
d.vector(F/'new-composition.pdf',74,129,812,269)
d.text('99.96% with soft states or hard macro boundaries',74,415,812,42,size=28,bold=True)
d.text('Hardening inside a macro destroys some behaviours.',74,463,812,32,size=23,color=MUTED)

d.slide('But the operation is not universally stable',source='Independent probe families; all 23 macros retained. This is input-distribution shift, separate from programme composition.')
d.vector(F/'new-input-shift.pdf',74,119,570,365)
d.text('Uniform inputs can hide context-dependent arithmetic.',665,159,225,140,size=29)
d.text('A reusable primitive needs counterexamples, not just a name.',665,340,225,132,size=25,color=MUTED)


d.slide('One extra mode explains much—but not all',source='Surrogates fitted to unlabelled neural I/O. 4,096 new hard programmes of lengths1–8 ×4 inputs; one frozen training seed.',notes='All-program IID fidelity81.4148%→96.3562% for one-mode→two-mode. Calibration coverage30/32transitions,3057/4096programmes; covered IID fidelity90.96%→99.29%. Binary two-mode10.63%, constants35.91%. These measure neural-surrogate agreement, not task correctness; unmodelled residual state remains.')
d.vector(F/'new-two-mode-fidelity.pdf',74,122,812,310)
statement('The control bit is useful; it is not a complete symbolic state.')

d.slide('Discretise at the right boundary',source='New macro(433,433) reverses both end blocks; absent from the training-inferred dictionary. Fixed held-out input probes.',notes='All47orderedpairs:79.7353%soft→91.4520%boundaryhard. Conditional43competentpairs:38373/44032=87.1480%→44012/44032=99.9546%; inside-HT projection1196/44032=2.7162%. HT,HT counted once. Binary accuracy is not rescued. Original trainingmacro controls have identical soft/boundary-hard predictions.')
d.vector(F/'new-boundary-repair.pdf',74,124,812,310)
statement('A projection can destroy a primitive—or make it reusable.')

d.slide('Temperature changes the execution protocol',source='Fixed weights, hard programme and suffix temperature; vary only the prefix output temperature. Not a training-collapse experiment.',notes='Source: primitive-semantics-temperature-20261203-v1. At every tested prefixtemperature, modalinputs are preserved. Fixedtag rescue1023/1024forP and1024/1024eachforR2/R4/R5, aggregate4095/4096; earlierflagbank4096/4096is a different inputseed. Do not round both to exact100%.')
d.vector(F/'new-prefix-temperature.pdf',74,120,812,310)
statement('Hardening erased a control signal; restoring that signal repairs output.')

d.slide('Search gains depend on the inference bias',source='One frozen interpreter. All11,200selected programmes audited through the original512-symbol forward. Gradient budgets differ; random phrases are sampled with replacement.',notes='Historical1000OOD:macro4beam29.93%vsrandom25.23%;macro8beam31.83%vsrandom30.07%;compiler8=51.07%. Independent200functions have27depth3/173depth4, unlike historical321/332/347atdepth2/3/4. Genericsearch fails there; compiler has explicit permutation+offset algebra. No query targets select candidates. Family-only permutation-plus-offset solver4200/4200; compiler results measure learned-library reachability, not a competitive algorithm. Expandedlibrary boundary reset gives no end-to-end gain; retained negative.')
d.vector(F/'slide-search-family.pdf',74,119,812,331)
d.text('A known-family solver gets 4,200 / 4,200 with no neural model.',74,462,812,36,size=23,bold=True)

d.slide('The edit family changed the conclusion',source='3 frozen languages × 5 paired fresh interpreters; 36 directions; 2,304 held-out-context trials. One parent-generator seed.',notes='Source: runs/meta-structure-frozen-20261203-v1. Train-image/even-context fitted editors, held-out odd-context scoring. Meta32 symbol-map gain+4.84375pp, positive5/5pairedD; null-adjusted+6.07899pp. Shared-target-competence restriction retains gain. This does not establish general grammar or independent base-generator replication.')
d.vector(F/'slide-local-edits.pdf',74,125,812,305)
statement('Meta-32 improves local symbol maps, despite losing distinctions.')

d.slide('Structure and information are separate axes',source='Finite empirical 64-category distributions across the same image bank. These are language statistics, not decoder accuracies.')
d.vector(F/'slide-information.pdf',74,125,812,310)
statement('Simpler local edits need not mean a better language overall.')

# Matched direct comparison completed before the earlier long searches were interrupted.
d.slide('Continuous control: fitting is not OOD transfer',source='Fixed 100k endpoints, one matched seed; same parameter count and initial tensors. Search comparison intentionally interrupted.',notes='Root independent NumPy reconstruction and hashes: docs/progress/evidence-audit.json. Categorical uses soft deterministic interface; continuous signed coefficients retain a scalar skip gate. Initial scaling/noise geometry differ by interface. Do not call categorical-hard vs continuous an otherwise identical inference operation.')
for x,title,a,b,fill in [(74,'Categorical (soft)','75.98% ID','12 / 30,000 OOD',YELLOW),(496,'Continuous','86.32% ID','2 / 30,000 OOD',BLUE)]:
 card(x,145,390,228,title,'',fill)
 d.text(a,x+15,222,360,60,size=40,align='center')
 d.text(b,x+15,309,360,42,size=27,align='center')
statement('Neither interface solves composition by direct inference here.')


d.slide('Annealing did not remove sampling noise',source='Our recipe: non-affine logit LayerNorm, then Gumbel noise, then temperature division. Gumbel-max law: Jang etal2017.',notes='This normalisation was inherited from our cube recipe; do not attribute it to the NLI paper. At fixed logits/noise, positive temperature cannot change argmax. The training trajectory can still change because gradients depend on temperature.')
d.math(r'\tilde z=\operatorname{softmax}\!\left(\frac{u+\eta g}{\tau_G}\right)',125,135,710,72,size=36)
d.math(r'\arg\max\tilde z=\arg\max(u+\eta g)',125,255,710,67,size=34)
d.math(r'\Pr(\arg\max\tilde z=i)=\operatorname{softmax}(u/\eta)_i',100,365,760,64,size=30)
statement('Temperature controls relaxation; noise scale controls sampling.',y=457)

d.slide('Vocabulary size also changed the noise regime',source='Exact upper bound for zero-mean logits with variance≤1. This bounds one-symbol agreement, not task accuracy.',notes='Cauchy–Schwarz gives maxlogit≤sqrt(V−1); Jensen bounds the sum of exponentials of remaining logits. Tight in zero-epsilonLayerNorm limit. Different sampled programmes can share semantics; no task-error bound follows. Related normalisation/confidence literature: Wei etal2022LogitNorm.')
d.math(r'p_{\max}\leq\left[1+(V-1)\exp\!\left(-\frac{V}{\eta\sqrt{V-1}}\right)\right]^{-1}',92,120,776,74,size=29)
d.vector(F/'new-normalised-gumbel-bound.pdf',140,216,680,224)
statement('At V=16 and unit noise, no symbol can exceed 80.58% reliability.')

d.slide('The confound is present in our checkpoints',source='Six frozen NLI checkpoints; identical 1,024 training specifications. Analytic Gumbel probabilities; no task-accuracy claim.',notes='Root audit: runs/nli-sampling-reliability-20261203-v1. Unitnoise all4modal agreement:warm512best73.18%,final88.34%;cold512best75.32%,final91.41%;warm16best11.04%,final22.51%. Generator hashes unchanged; LayerNorm assumptions checked. Noise-scale counterfactuals hold logits fixed; they do not show effects of retraining.')
d.vector(F/'new-sampling-reliability.pdf',74,126,812,308)
statement('A vocabulary ablation was also a sampling-reliability ablation.')


d.slide('Training with 16 is different from retaining 16',source='Exact hard-programme compaction plus the normalised-Gumbel bound. This diagnoses a comparison confound, not a retraining result.',notes='The original generator was trained with512normalisedlogits, although only16symbols remainedactive. Pruning unusedoutputrows preserves hardargmax and consumerlookup on the auditedcorpus, but training a16-logitgenerator changes the normalisation/noise geometry. This does not establish semantically larger vocabulary as necessary.')
card(74,145,390,222,'Large training vocabulary','512 normalised logits during learning.\n16 active symbols at deployment.',GREEN)
card(496,145,390,222,'Small training vocabulary','16 normalised logits throughout learning.\nA different attainable sampling margin.',YELLOW)
statement('A small executable library need not require a small training channel.')


d.section(4,'What happened in the visual models','Completed matched controls: twelve primary models and six adaptive hard-forward runs.')

d.slide('Shared predicates did not improve hard accuracy',source='4 architectures ×3 independent seeds, fixed24k updates; matched data/initial components. New images are not a new structural holdout.',notes='All12 terminal endpoints and all18includingSTE independently rescored by root. New-bank hard mean:whole94.10%,shared82.59%,slot-specific94.31%,pooled64.93%with failedseed2retained. Sharedsoft93.08%. OldOODis exposeddevelopment; slot-specificmean76.92%vswhole67.90%is only3seeds and one negativepairedcontrast. No confirmatoryOODclaim.')
d.vector(F/'slide-visual-primary.pdf',74,127,812,305)
statement('The shared model’s soft competence does not survive argmax.')

d.slide('Four slots often repeat one symbol',source='512 equal-weight independently rendered goal images; all3 generator seeds shown. Counts refer to IDs, not assigned human meanings.',notes='Shared all-four-identical74–85%,mean distinctIDs1.16–1.28, messageentropy4.23–4.50bits. Whole distinctIDs3.45–3.70. EqualIDdoes not imply equalmeaning acrossposition-specificdictionaries. Repetition is observed; symmetry/noise as its trainingcause remains a hypothesis. Sharedsoft slotJS.0225–.0477bits, farbelowwhole.834–.920.')
d.vector(F/'slide-visual-repetition.pdf',74,126,812,311)
statement('Available code capacity is not the capacity the model uses.')

d.slide('Part of the loss cannot be fixed by a new D',source='Shared models on original ID boards; empirical same-board hard-code oracle bound. Means and all3seeds.',notes='Sharedsoft95.23%,nativebaghardceiling87.81%,observedhard84.91%; at least7.42ppof10.32ppsoft-hardgap is unavoidable for a deterministichard-codeinterpreter on thisfiniteinputdistribution. Newbankceiling97.50%versushard82.59%leavesmore residualroom; ceiling is not a guaranteedachievableaccuracy.')
d.vector(F/'slide-visual-floor.pdf',74,124,812,305)
statement('Hardening has merged distinctions that soft messages retained.')

d.slide('Soft amplitudes still carry useful information',source='Frozen models; 1,024 new boards,8paired noise draws. All3seeds; category-cluster uncertainty retained. No training updates.',notes='Prospective hypothesis that noisyhard rescuesrepeatedMAPmessages failed: sharednoisyhard−MAP−4.33to−5.58ppoverall and−2.31to−2.92pponrepeatedmessages. Noisysoft88.86%mean is betterthanMAPhard82.26%mean; noisyhardisworse. This diagnoses deploymentchannels, not the cause oftrainingrepetition. Allfourconditions shareexactqueries/checkpoints.')
d.vector(F/'slide-visual-noise.pdf',74,127,812,310)
statement('Sampling hard symbols did not recover the soft model’s performance.')

d.slide('Hard-forward training repairs only part of the gap',source='Adaptive6-run follow-up: same initial tensors, data, noise and schedules; exact one-hot forward, relaxed backward. All seeds retained.',notes='Sharednewbankhardgains+5.03,+3.33,+4.83ppoverrelaxedtraining; stillbelowwhole-messagecontrol. OldOODeffectschange sign. The pooledseed2failureisretainedinrelaxedmean; STErecoveryofthatseedisnotconsistentOODimprovement. A234-checkpointaudit verifies sampler/RNGstates andAdamcounts acrossall18models.')
d.vector(F/'slide-visual-hard-training.pdf',74,127,812,310)
statement('A smaller deployment gap is not yet better OOD generalisation.')

d.slide('Perfect agreement can hide a collapsed language',source='Retained pooled seed2 failure; guarded audit of2,752 permitted original +512newcandidate images. One failed seed, not a universal claim.',notes='Onehardcode, identicalcandidatefeaturevectors, thirdReLUallzero. Fixed-overwritecodeequality100%; taskaccuracy14.29%oldID,14.26%newbank. Failurebegan beforeReLUdeath, so deadperception is a terminalmechanism, not a proveninitialcause. Priorancillarysealed-pixelinferenceexposure was disclosed; guardedreruns reproduceallreportedmetrics.')
card(74,148,390,214,'Code equality','',YELLOW)
card(496,148,390,214,'Selection accuracy','',BLUE)
d.text('100%',94,236,350,76,size=58,align='center')
d.text('14.29%',516,236,350,76,size=58,align='center')
d.text('One code. Identical candidate features.',74,403,812,45,size=29)
statement('Consistency must be assessed alongside retained information and competence.',y=456)


d.slide('A tiny symbolic basis spans this benchmark',source='Exact permutation-group calculation on fitted canonical functions; fixed list length20. This is algebraic expressivity, not a neural execution guarantee.',notes='Among subsets ofR1,V,P,E, unique smallestfullS20generator subsetisR1andE. Eorderszero-basedevenpositionsbeforeoddpositions. AddingglobalincrementI1generatesS20×C100withunrestrictedwordlength. No claimofshort/minimalprogrammes, minimalamongallpossiblecompositebases, or universallycorrectneuralcomposition. SymPywordexpansionwasinterruptedandretained.')
d.math(r'\langle R_1,E\rangle=S_{20}',165,136,630,75,size=38)
d.math(r'\langle R_1,E,I_1\rangle=S_{20}\times C_{100}',120,260,720,75,size=34)
d.text('Rotate one position · even positions first · increment one',74,383,812,45,size=27)
statement('This algebra does not guarantee reliable neural execution.')
