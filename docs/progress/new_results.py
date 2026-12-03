# Executed in build.py's deck namespace. Only completed saved results belong here.
d.section(3,'What the new tests reveal','Causal mechanisms and structural changes; their limits are part of the result.')

d.slide('A tiny tail changes a symbol’s meaning',source='Frozen cold-generator 63k checkpoint; 256 independent calibration lists, 1,024 test lists per condition; one training seed.',notes='Source: runs/primitive-semantics-flag-20261203-v1. Prefix433 preserves every modal input value on these1024testlists. Residual mean mass0.006860881578177214; template dominant integer3 (categorical index4; index0padding). Root reconstructed all168condition scores from saved predictions.')
d.math(r'\operatorname{argmax}F_{84}(\operatorname{onehot}(x))= x+2\quad(\mathrm{mod}\ 100)',95,139,770,64,size=31)
d.box(90,240,780,106,YELLOW)
d.math(r'\operatorname{argmax}F_{84}\!\left((1-\epsilon)\operatorname{onehot}(x)+\epsilon e_3\right)=\operatorname{PairSwap}(x)',110,255,740,72,size=29)
d.text('ε ≈ 0.00686 at each position · argmax values unchanged',110,381,740,48,size=29,align='center')
statement('The probability tail carries control information.')

d.slide('Erase, replace, and shuffle the tail',source='All four suffixes: fixed value-3 injection gives 100% on 1,024 fresh lists. Equal-mass uniform softening gives 0%.',notes='Interventions calibrated from prefix state only, without suffix targets. Native prefix pair-swap is1023/1024; other three1024/1024. Hardening removes intended permutation; resulting arithmetic agreement100%. Labelled task forms are used for scoring, not calibration.')
d.vector(F/'slide-flag.pdf',74,123,812,319)
statement('The identity of the small probability mass matters.')

d.slide('A switch, not generic uncertainty',source='Frozen interpreter, fixed hard symbol84. Dose curve on the same1,024 test inputs; ε chosen from separate calibration.')
d.vector(F/'new-flag-dose.pdf',130,117,700,326)
statement('Argmax traces hide the state that controls execution.')

d.slide('Does the displayed list describe the state?',source='An exact state abstraction must preserve distinctions that affect future execution. This is a diagnostic criterion, not a novelty claim.')
d.math(r'\alpha(s)=\operatorname{argmax}s',160,128,640,60,size=33)
d.text('For a symbol to operate on the displayed list alone:',74,216,812,42,size=27)
d.math(r"\alpha(s)=\alpha(s^\prime)\quad\Longrightarrow\quad\alpha(F_z(s))=\alpha(F_z(s^\prime))",92,282,776,69,size=31)
d.box(105,390,750,74,YELLOW)
d.text('The value-3 intervention is a counterexample.',122,410,716,48,size=29,align='center')

d.slide('Learned fragments really can compose',source='All23 training-task macros retained. Headline conditional on21 individually competent macros:441 ordered pairs ×128 fresh inputs.',notes='Source: runs/primitive-semantics-20261203-v1 and primitive-semantics-figures-20261203-v1/audit.json. 56,423/56,448 correct for competent pairs; boundary-hard predictions identical to soft. Every-token hardening65.53%. H and T learned identity and fail; all529pairs are visible. Oracle-selected composition is not support-only programme inference.')
d.vector(F/'new-composition.pdf',74,129,812,269)
d.text('99.96% with soft states or hard macro boundaries',74,415,812,42,size=28,bold=True)
d.text('Hardening inside a macro destroys some behaviours.',74,463,812,32,size=23,color=MUTED)

d.slide('But the operation is not universally stable',source='Independent probe families; all23 macros retained. This is input-distribution shift, separate from programme composition.')
d.vector(F/'new-input-shift.pdf',74,119,570,365)
d.text('Uniform inputs can hide context-dependent arithmetic.',665,159,225,140,size=29)
d.text('A reusable primitive needs counterexamples, not just a name.',665,340,225,132,size=25,color=MUTED)

d.slide('The edit family changed the conclusion',source='3 frozen languages ×5 paired fresh interpreters; 36 directions; 2,304 held-out-context trials. One parent-generator seed.',notes='Source: runs/meta-structure-frozen-20261203-v1. Train-image/even-context fitted editors, held-out odd-context scoring. Meta32 symbol-map gain+4.84375pp, positive5/5pairedD; null-adjusted+6.07899pp. Shared-target-competence restriction retains gain. This does not establish general grammar or independent base-generator replication.')
d.vector(F/'slide-local-edits.pdf',74,125,812,305)
statement('Meta-32 improves local symbol maps, despite losing distinctions.')

d.slide('Structure and information are separate axes',source='Finite empirical64-category distributions across the same image bank. These are language statistics, not decoder accuracies.')
d.vector(F/'slide-information.pdf',74,125,812,310)
statement('Simpler local edits need not mean a better language overall.')

# Matched direct comparison completed before the earlier long searches were interrupted.
d.slide('Continuous control: fitting is not OOD transfer',source='Fixed100k endpoints, one matched seed; same parameter count and initial tensors. Search comparison intentionally interrupted.',notes='Root independent NumPy reconstruction and hashes: docs/progress/evidence-audit.json. Categorical uses soft deterministic interface; continuous signed coefficients retain a scalar skip gate. Initial scaling/noise geometry differ by interface. Do not call categorical-hard vs continuous an otherwise identical inference operation.')
for x,title,a,b,fill in [(74,'Categorical (soft)','75.98% ID','12 / 30,000 OOD',YELLOW),(496,'Continuous','86.32% ID','2 / 30,000 OOD',BLUE)]:
 card(x,145,390,228,title,'',fill)
 d.text(a,x+15,222,360,60,size=40,align='center')
 d.text(b,x+15,309,360,42,size=27,align='center')
statement('Neither interface solves composition by direct inference here.')
