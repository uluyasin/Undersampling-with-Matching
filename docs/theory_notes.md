# Theory of matching-based undersampling (MUS-BS, MUS-BO, MUS-CS, MUS-CO)

> Citation keys (`\citep{...}`) refer to the BibTeX entries in `docs/references.bib` (the manuscript bibliography). The one key used here that is not in that file is `vonneumann1953certain`: J. von Neumann (1953), "A certain zero-sum two-person game equivalent to the optimal assignment problem", in *Contributions to the Theory of Games (AM-28), Volume II*, pp. 5-12, Princeton University Press, doi:10.1515/9781400881970-002.


*Notes for the methods section. Mathematics is written in LaTeX ($\dots$) so that statements and proofs can be pasted into the manuscript. Every property below is also checked numerically in `test_matchsampling.py` (Section 8).*

---

## 0. Setting and notation

Let $P=\{x_1,\dots,x_p\}\subset\mathbb{R}^d$ be the minority training instances and $N=\{z_1,\dots,z_n\}\subset\mathbb{R}^d$ the majority training instances (after median imputation and MinMax scaling fitted on the training fold), and let $d(\cdot,\cdot)$ be the Euclidean distance. The undersampler must return a subset $S\subseteq N$ of prescribed size $m$, $1\le m\le n$ (with `sampling_strategy='auto'` $m=p$; with a float $\alpha\in(0,1]$, $m=\lfloor p/\alpha\rfloor$, which is the imbalanced-learn convention also used by `RandomUnderSampler`). The minority class is never modified.

**Capacities.** For the boundary arm each minority instance receives a capacity
$$q_i\in\{\lfloor m/p\rfloor,\lceil m/p\rceil\},\qquad \sum_{i=1}^p q_i=m,$$
where the $m \bmod p$ instances with the larger capacity are chosen by a seeded random permutation (no randomness is involved when $p\mid m$, in particular for `'auto'`, where $q_i=1$).

**Global pair order (boundary arm).** Define the strict total order $\prec$ on $P\times N$ (identified with index pairs $(i,j)$) by
$$(i,j)\prec(i',j')\iff \big(d(x_i,z_j),\,i,\,j\big)<_{\mathrm{lex}}\big(d(x_{i'},z_{j'}),\,i',\,j'\big).$$
The *distance-induced* (symmetric) preferences are: minority $i$ prefers $z_j$ to $z_{j'}$ ($j\succ_i j'$) iff $(i,j)\prec(i,j')$, and majority $j$ prefers $x_i$ to $x_{i'}$ ($i\succ_j i'$) iff $(i,j)\prec(i',j)$. Hence each side ranks the other by distance, ties being broken by index, and **both sides are induced by the same global order**; all lists are complete and strict.

**Hospitals/residents (HR).** In the instance $\mathcal H=(P,N,q,\succ)$ minority instances are *hospitals* with capacities $q_i$ and majority instances are *residents*. A *matching* $M\subseteq P\times N$ assigns every resident to at most one hospital and hospital $i$ to at most $q_i$ residents; $M(i)$ and $M(j)$ denote assignees and partner. A pair $(i,j)\notin M$ *blocks* $M$ if
(a) $j$ is unassigned or $i\succ_j M(j)$, and (b) $|M(i)|<q_i$ or $j\succ_i w$ for some $w\in M(i)$.
$M$ is *stable* if no pair blocks it. The *selected subset* of $M$ is $S(M)=\{z_j: M(j)\neq\emptyset\}$; MUS-BS returns $S(M)$ for the stable matching $M$.

**Roommates (SR).** For the coverage arm, agents are the points of the current majority subset $S=\{z_1,\dots,z_s\}$ (indexed by their position). The key of an unordered pair is $\kappa(\{a,b\})=(d(z_a,z_b),\min(a,b),\max(a,b))$, which is injective, so $\kappa$ induces a strict total order on pairs. Agent $a$ prefers $b$ to $c$ iff $\kappa(\{a,b\})<_{\mathrm{lex}}\kappa(\{a,c\})$ (i.e. by distance, ties broken by the index of the other agent). A *matching* is a set of disjoint pairs; $\{a,b\}\notin M$ *blocks* $M$ if each of $a,b$ is unmatched or prefers the other to its partner; $M$ is *stable* if nothing blocks it.

**Measures.** For a finite set $A$ let $\mu_A=\frac1{|A|}\sum_{a\in A}\delta_a$. For the capacities above let $\alpha_q=\sum_i\frac{q_i}{m}\delta_{x_i}$ (for `'auto'` $\alpha_q=\mu_P$). $W_1$ is the 1-Wasserstein (Kantorovich–Rubinstein) distance with ground metric $d$: $W_1(\mu,\nu)=\min_{\gamma\in\Pi(\mu,\nu)}\sum\gamma_{ab}\,d(a,b)$; it is a metric on probability measures, in particular it satisfies the triangle inequality \citep[Ch.~6]{villani2009optimal}. $\operatorname{cost}(M)=\sum_{\{a,b\}\in M}d(a,b)$ and $\operatorname{diam}(A)=\max_{a,b\in A}d(a,b)$.

**Algorithms (summary).**
* **Greedy-HR.** Scan the pairs of $P\times N$ in increasing $\prec$-order and accept $(i,j)$ iff $i$ has a free seat and $j$ is unassigned.
* **Greedy-SR.** Scan the unordered pairs of $S$ in increasing $\kappa$-order and accept $\{a,b\}$ iff both are unmatched.
* **MUS-BS** returns the residents of the stable HR matching (Greedy-HR for symmetric preferences; minority-proposing deferred acceptance for the asymmetric Mahalanobis ablation).
* **MUS-BO** replicates $x_i$ $q_i$ times and solves the rectangular assignment problem $\min_\sigma\sum_t d(x_{i(t)},z_{\sigma(t)})$ over injections $\sigma$ from the $m$ copies into $N$.
* **MUS-CS / MUS-CO.** Starting from $S_0=N$, while $|S_{t-1}|=s>m$: compute the stable roommates matching (CS) or a minimum-weight maximum-cardinality matching (CO) $M_t$ of the candidate graph $G_k(S_{t-1})$ (Section 7); if $\lceil s/2\rceil\ge m$ (*full round*) delete one member of every pair of $M_t$, otherwise (*partial final round*) delete one member of each of the $r=s-m$ cheapest pairs of $M_t$ (ties by $\kappa$). The member kept is chosen by a seeded fair coin (`keep_rule='random'`) or is the one closer to $P$ (`keep_rule='boundary'`). An unmatched point (odd $s$) is always kept. The output size is exactly $m$.

---

## 1. P1 — uniqueness of the stable matching and correctness of the greedy algorithms

### Theorem 1 (HR with distance-induced preferences)
*Let the preferences of $\mathcal H$ be induced by the global order $\prec$. Then:*
1. *The Greedy-HR matching $M_g$ is stable.*
2. *$M_g$ is the unique stable matching of $\mathcal H$.*
3. *If $m=\sum_i q_i\le n$, every hospital is full in $M_g$; in particular $|S(M_g)|=m$.*

*Consequently the minority-proposing and the majority-proposing deferred-acceptance algorithms (which always return stable matchings; \citealp{gale1962college,roth1984evolution}) both return $M_g$.*

**Proof.** Write $e_1\prec e_2\prec\dots\prec e_{pn}$ for all pairs and $M_t$ for the greedy matching after step $t$ ($M_0=\emptyset$). Two monotonicity facts are immediate: (O1) accepted pairs are never removed, so $M_0\subseteq M_1\subseteq\dots\subseteq M_{pn}=M_g$; (O2) consequently "hospital $i$ is full" and "resident $j$ is assigned" are monotone in $t$.

*(1) Stability.* Suppose $(i,j)\notin M_g$ blocks $M_g$ and let $t$ be its step. The pair was rejected, so at step $t$ either (α) $j$ was assigned, via a pair $(i',j)\prec(i,j)$; by (O1) $M_g(j)=i'$ and, since the restriction of $\prec$ to the column $j$ is $j$'s preference, $i'\succ_j i$, contradicting (a); or (β) $i$ was full, with $q_i$ pairs all $\prec(i,j)$; by (O1) these are exactly $M_g(i)$, so $i$ is full in $M_g$ and prefers every assignee to $j$, contradicting (b).

*(2) Uniqueness.* Let $M$ be stable. **Step A: $M_g\subseteq M$.** Otherwise let $e=(i,j)$ be the $\prec$-first pair of $M_g\setminus M$, accepted at step $t$. By minimality every pair of $M_{t-1}$ (all of which precede $e$) lies in $M$. At step $t$, $j$ was unassigned and $|M_{t-1}(i)|=k<q_i$.
*Resident side.* Suppose $M(j)=i'\neq i$ with $(i',j)\prec(i,j)$. When $(i',j)$ was scanned, $j$ was unassigned (it is unassigned until step $t$), so $(i',j)$ was rejected because $i'$ was full with $q_{i'}$ pairs preceding $(i',j)$, hence preceding $e$, hence in $M$. Together with $(i',j)\in M$, hospital $i'$ would have $q_{i'}+1$ assignees in $M$ — impossible. Therefore $j$ is unassigned in $M$ or $i\succ_j M(j)$.
*Hospital side.* If $|M(i)|<q_i$, then $(i,j)$ blocks $M$, a contradiction. So $|M(i)|=q_i>k$ and there is $j''\in M(i)\setminus M_{t-1}(i)$, $j''\neq j$. If $(i,j'')\prec(i,j)$, the greedy rejected $(i,j'')$ at a step where $i$ was not full (it is not full before step $t$), hence $j''$ was already assigned to some $i'''$ through a pair $(i''',j'')\prec(i,j'')\prec e$; this pair is in $M$, and $i'''\neq i$ because $j''\notin M_{t-1}(i)$; so $j''$ would have two partners in $M$ — impossible. Hence $(i,j)\prec(i,j'')$, i.e. $j\succ_i j''\in M(i)$. Both conditions of a blocking pair hold for $(i,j)$ — contradicting the stability of $M$.
**Step B: $M\subseteq M_g$.** Let $(i,j)\in M\setminus M_g$. By Step A, a partner of $j$ in $M_g$ would also be its partner in $M$, so $j$ is unassigned in $M_g$. By (1) $(i,j)$ does not block $M_g$, so $i$ is full in $M_g$; by Step A $M_g(i)\subseteq M(i)$, and $j\in M(i)\setminus M_g(i)$ gives $|M(i)|\ge q_i+1$ — impossible. Hence $M=M_g$.

*(3) Fullness.* If $|M_g(i)|<q_i$ for some $i$, then $|M_g|<m\le n$, so some resident $j$ is unassigned in $M_g$. When $(i,j)$ was scanned, $i$ had a free seat and $j$ was unassigned (O2), so it would have been accepted — a contradiction. $\square$

*Remark (related uniqueness conditions).* For one-to-one markets, uniqueness under such aligned (globally ranked) preferences is also covered by the sufficient conditions for a unique stable matching of \citet{eeckhout2000uniqueness} and \citet{clark2006uniqueness}; Theorem 1 gives a direct proof for the many-to-one (capacitated) case used here.

*Remark (ties).* Uniqueness is relative to the strict order $\prec$; with genuinely tied distances (duplicated rows), a different tie-breaking rule may select a different set. The implementation uses one fixed rule (distance, then index) on both sides and computes all distances with one bitwise-symmetric routine, so the induced order is consistent.

### Theorem 2 (roommates with distance-induced preferences)
*Let $S$ be a set of $s\ge 2$ agents with the distance-induced preferences above. Then:*
1. *The Greedy-SR matching $M_g$ is stable (existence).*
2. *$M_g$ is the unique stable matching (uniqueness).*
3. *Exactly $s \bmod 2$ agents are unmatched in $M_g$.*
4. *$M_g$ coincides with the outcome of repeated mutual-nearest-neighbour (MNN) pairing, performed one pair or any batch of MNN pairs at a time; the first $r$ pairs accepted by Greedy-SR are the $r$ $\kappa$-smallest pairs of $M_g$.*

This is the geometric stable roommates setting of \citet{arkin2009geometric} and a special case of roommates with globally ranked pairs \citep{abraham2008stable}; general roommates instances need not admit a stable matching \citep{gale1962college,irving1985efficient}. We give a self-contained proof.

**Proof.** (1) Suppose $\{a,b\}\notin M_g$ blocks $M_g$. When $\{a,b\}$ was scanned one of them, say $a$, was already matched through a pair $\{a,c\}$ with $\kappa(\{a,c\})<\kappa(\{a,b\})$; accepted pairs are never removed, so $a$ prefers its final partner $c$ to $b$ — a contradiction.
(2) Let $M$ be stable. *$M_g\subseteq M$:* otherwise let $e=\{a,b\}$ be the $\kappa$-first pair of $M_g\setminus M$; all earlier greedy pairs are in $M$, and $a,b$ were free before $e$ was accepted. If $a$ is matched in $M$ to some $c$ with $\kappa(\{a,c\})<\kappa(e)$, then when $\{a,c\}$ was scanned $a$ was free, so $c$ was already matched by an earlier greedy pair $\{c,c'\}$, $c'\neq a$, which belongs to $M$ — then $c$ has two partners in $M$, impossible. Hence $a$ is unmatched in $M$ or prefers $b$ to $M(a)$; symmetrically for $b$; so $e$ blocks $M$ — a contradiction. *$M\subseteq M_g$:* if $\{a,b\}\in M\setminus M_g$, then $a$ and $b$ are unmatched in $M_g$ (a partner in $M_g\subseteq M$ would be a second partner in $M$), and two unmatched agents with complete lists block $M_g$, contradicting (1).
(3) Two unmatched agents always form a blocking pair (complete lists), so at most one agent is unmatched; parity gives exactly $s\bmod 2$.
(4) For a set $F$ of free agents call $\{a,b\}\subseteq F$ an MNN pair of $F$ if $b$ is $a$'s first choice in $F$ and $a$ is $b$'s first choice in $F$. The $\kappa$-minimal pair of $F$ is an MNN pair, and MNN pairs are pairwise disjoint (first choices are unique). *Claim:* if $\{a,b\}$ is an MNN pair of $F$ and $M_F$ is the unique stable matching of the sub-instance on $F$, then $\{a,b\}\in M_F$ and $M_F\setminus\{\{a,b\}\}=M_{F\setminus\{a,b\}}$. Indeed, if $\{a,b\}\notin M_F$, each of $a,b$ prefers the other to anybody else in $F$, so they block $M_F$; and $M_F\setminus\{\{a,b\}\}$ is stable on $F\setminus\{a,b\}$ (a blocking pair there would block $M_F$, because preferences are restrictions and partners are unchanged), hence equals $M_{F\setminus\{a,b\}}$ by (2). An MNN pair of $F$ remains an MNN pair after deleting a disjoint MNN pair (first choices are unaffected). Induction on $|F|$ shows that removing MNN pairs one at a time or in batches produces $M_F$; Greedy-SR is the special case that always removes the $\kappa$-minimal pair, and it accepts pairs in increasing $\kappa$ order. $\square$

*Corollary (implementation).* MUS-CS computes $M_g$ exactly by a lazy heap version of Greedy-SR (each agent keeps an exact $\kappa$-sorted prefix of its preference list; exhausted prefixes are refilled exactly from the currently free agents). A partial final round thins the first $r$ greedy pairs, which are the $r$ closest pairs of the stable matching.

---

## 2. P2 — the selected subset does not depend on the proposing side (any strict preferences)

### Theorem 3 (rural-hospitals invariance)
*Let $\mathcal H$ be an HR instance with complete strict (otherwise arbitrary) preference lists and capacities with $\sum_iq_i=m\le n$. Then (i) every hospital is full in every stable matching, and (ii) all stable matchings select the same set of residents, $S(M)=S(M')$, and give each hospital the same number $q_i$ of residents. In particular, minority-proposing and majority-proposing deferred acceptance select the same majority subset, although the minority–majority assignment (and hence the radii of Theorem 4) may differ.*

**Proof.** (i) If hospital $i$ is under-subscribed in a stable $M$, then $|M|<m\le n$ and some resident $j$ is unassigned; with complete lists $(i,j)$ blocks $M$.
(ii) Let $M_R$ be the resident-optimal stable matching, produced by resident-proposing deferred acceptance; it exists and every resident weakly prefers $M_R$ to any other stable matching (\citealp{gale1962college}, who proved it for the college admissions model, i.e.\ HR; see also \citealp{roth1984evolution,roth1990two}). Let $M$ be any stable matching and $j$ a resident assigned in $M$. Since lists are complete, being assigned is better for $j$ than being unassigned, so $j$ is assigned in $M_R$. Thus $S(M)\subseteq S(M_R)$, and $|S(M)|=|S(M_R)|=m$ by (i); hence $S(M)=S(M_R)$. The hospital counts are all $q_i$ by (i). $\square$

*Reduction and general form.* The general statement — for incomplete lists, the set of assigned residents and the number of residents of each hospital are the same in all stable matchings — is the **rural hospitals theorem** \citep{roth1986allocation,gale1985some}; for the one-to-one case see \citet{mcvitie1970stable}. It follows from the one-to-one case by the standard *cloning* reduction (\citealp[Sec.~1.6]{gusfield1989stable}; \citealp[Ch.~5]{roth1990two}): replace hospital $i$ by $q_i$ posts $i^1,\dots,i^{q_i}$, each with $i$'s list, and replace $i$ in each resident's list by $i^1\succ i^2\succ\dots\succ i^{q_i}$. In every stable matching of the cloned marriage instance the posts of $i$ hold $i$'s residents in decreasing $\succ_i$ order with empty posts last (otherwise a resident at a later post and an earlier post block), and collapsing posts to hospitals is a bijection between stable matchings of the two instances that preserves the set of matched residents. The direct proof above suffices for the complete lists used here.

*Relevance.* The asymmetric ablation (class-conditional Mahalanobis preferences, Ledoit--Wolf covariances \citealp{ledoit2004well}) has no globally ranked structure and may have several stable matchings, but by Theorem 3 its **selected subset is well defined** independently of the algorithmic choice; the implementation uses minority-proposing deferred acceptance.

---

## 3. P3 — ball characterisation of the boundary-stable subset

### Theorem 4 (union of adaptive balls)
*Assume that each minority instance $i$ ranks the majority by $(\delta(x_i,z_j),j)$ in lexicographic order, where $\delta$ is a metric (Euclidean for MUS-BS; the minority-class Mahalanobis metric in the asymmetric ablation), that the majority preferences are arbitrary strict complete lists, and that $m\le n$. Let $I=\{i:q_i\ge1\}$. For a stable matching $M$ with selected set $S$, let $w_i$ be the $\succ_i$-worst assignee of $i\in I$ and $r_i=\delta(x_i,z_{w_i})=\max_{j\in M(i)}\delta(x_i,z_j)$. Then:*
1. *(exact form) $S=\{z_j\in N:\ \exists i\in I,\ (\delta(x_i,z_j),j)\le_{\mathrm{lex}}(r_i,w_i)\}$;*
2. *(sandwich) $N\cap\bigcup_{i\in I}B^\circ_\delta(x_i,r_i)\ \subseteq\ S\ \subseteq\ N\cap\bigcup_{i\in I}\bar B_\delta(x_i,r_i)$;*
3. *(general position) if no unselected majority instance lies on a sphere $\partial B_\delta(x_i,r_i)$ — which holds with probability one when the data have a density — then $S=N\cap\bigcup_{i\in I}\bar B_\delta(x_i,r_i)$;*
4. *(consequences) the $\delta$-nearest majority neighbour of every $x_i$, $i\in I$, is selected, and $r_i\ge\rho_{q_i}(x_i)$, the distance from $x_i$ to its $q_i$-th nearest majority instance.*

**Proof.** (1) "$\subseteq$": if $z_j\in S$ and $M(j)=i$, then $(\delta(x_i,z_j),j)\le_{\mathrm{lex}}(r_i,w_i)$ by the definition of $w_i$ as the worst assignee. "$\supseteq$": let $z_j\notin S$ and $(\delta(x_i,z_j),j)\le_{\mathrm{lex}}(r_i,w_i)$ for some $i\in I$; since $w_i\in S$ we have $j\neq w_i$, so the inequality is strict, i.e. $j\succ_i w_i$. By Theorem 3(i) $i$ is full, and $j$ is unassigned, so $(i,j)$ blocks $M$ — a contradiction. (2) follows from (1): $\le_{\mathrm{lex}}$ implies $\delta\le r_i$, and $\delta<r_i$ implies $<_{\mathrm{lex}}$. (3) Under the assumption, an unselected point in $\bar B_\delta(x_i,r_i)$ would satisfy $\delta(x_i,z_j)<r_i$, contradicting (1). (4) The nearest neighbour is first in $i$'s list, so it satisfies the condition in (1); and $M(i)$ contains $q_i$ distinct points within distance $r_i$ of $x_i$. $\square$

*Necessity of the extra assumption.* Equality with the union of closed balls (statement P3 in its original form) is **false without general position**: with one minority point, $q_1=1$ and two majority points at the same distance, only one of them is selected although both lie in $\bar B(x_1,r_1)$. The tests therefore check the exact form (1) and the sandwich (2) on data with ties, and equality (3) on continuous data.

*Contrast with NearMiss-3.* In imbalanced-learn, NearMiss-3 first keeps $T=\bigcup_{i}\mathrm{kNN}_N(x_i)$ with a **fixed** $k$ (`n_neighbors_ver3`, default 3), i.e. (up to ties) $T=N\cap\bigcup_i\bar B(x_i,\rho_k(x_i))$, and then retains from $T$ the instances whose mean distance to their nearest minority instances is largest \citep{zhang2003knn}. Its radii are fixed per point, neighbourhoods overlap, and $|T|$ ranges anywhere between $k$ and $kp$, so the target size cannot be guaranteed. In MUS-BS the radii $r_i$ are **endogenous**: they result from competition for exclusive assignments and adapt so that the balls jointly contain exactly $m$ selected points, each "owned" by one minority instance; in crowded regions radii grow beyond $\rho_{q_i}(x_i)$.

---

## 4. P4 — MUS-BO is a Wasserstein projection

### Theorem 5
*For $S\subseteq N$ with $|S|=m$,*
$$\min_{S\subseteq N,\ |S|=m}W_1(\alpha_q,\mu_S)=\frac1m\min_{\sigma}\sum_{t=1}^m d\big(x_{i(t)},z_{\sigma(t)}\big),$$
*where the $m$ copies $t$ have owners $i(t)$ ($q_i$ copies of $x_i$) and $\sigma$ ranges over injections from the copies into $N$. The image $\sigma^*(\{1,\dots,m\})$ of any optimal injection attains the minimum. MUS-BO computes an optimal injection, hence*
$$S_{\mathrm{BO}}\in\operatorname*{arg\,min}_{|S|=m}W_1(\alpha_q,\mu_S).$$

**Proof.** Fix $S$ and write $C_S(t,z)=d(x_{i(t)},z)$ for $z\in S$. Any coupling $\gamma\in\Pi(\alpha_q,\mu_S)$ (row sums $q_i/m$, column sums $1/m$) splits into $\Pi_{tz}=\gamma_{i(t)z}/q_{i(t)}$, a nonnegative $m\times m$ matrix with all row and column sums $1/m$ and the same cost $\sum_{t,z}\Pi_{tz}C_S(t,z)=\sum_{i,z}\gamma_{iz}d(x_i,z)$; conversely aggregating the rows of any such $\Pi$ by owner gives a coupling with the same cost. Hence
$W_1(\alpha_q,\mu_S)=\frac1m\min\{\langle B,C_S\rangle: B\ \text{doubly stochastic}\}$ with $B=m\Pi$. A linear function on the Birkhoff polytope attains its minimum at a vertex, and by the Birkhoff–von Neumann theorem the vertices are the permutation matrices \citep[see, e.g.,][Ch.~2]{vonneumann1953certain,peyre2019computational}. Therefore $W_1(\alpha_q,\mu_S)=\frac1m\min_{\pi}\sum_tC_S(t,\pi(t))$ over bijections $\pi$ between copies and $S$. Minimising additionally over $S$ is the same as minimising over injections $\sigma$ from copies into $N$ (with $S=\operatorname{im}\sigma$), which is the rectangular assignment problem solved exactly by `scipy.optimize.linear_sum_assignment` (shortest augmenting paths; \citealp{jonker1987shortest,crouse2016implementing}). $\square$

*Remarks.* (i) For `'auto'` $\alpha_q=\mu_P$: MUS-BO returns an $m$-point majority subsample whose empirical measure is $W_1$-closest to the minority empirical measure. When $p\nmid m$ the target measure $\alpha_q$ depends on the seeded allocation of the remainder capacities. (ii) Ties in the assignment problem may make the argmin non-unique; the solver returns one minimiser deterministically. (iii) *TU-stability.* With pair values $a_{tj}=C-d(x_{i(t)},z_j)$, $C\ge\max d$, the rectangular assignment problem is the linear programme of the Shapley--Shubik assignment game between the $m$ copies and the majority instances \citep{shapley1971assignment}. Its core is non-empty and coincides with the set of optimal dual solutions $(u,v)$ of the assignment LP, so the MUS-BO assignment together with any optimal dual is a stable outcome *with transferable utility* (no copy--majority pair can both gain by re-matching with side payments), whereas MUS-BS is stable *without* transfers (Theorems 1--3): the two boundary variants are the NTU and TU stability notions of the same market. (iv) Since the stable matching of Theorem 1 is a feasible injection, $\operatorname{cost}(M_{\mathrm{BO}})\le\operatorname{cost}(M_g)$, and $W_1(\alpha_q,\mu_{S_{\mathrm{BS}}})\ge\operatorname{cost}(M_{\mathrm{BO}})/m$.

---

## 5. P5 — the coverage arm controls the Wasserstein distance to the full majority

### Lemma 6 (pair thinning)
*Let $S$ be a finite set with $s=|S|$, let $M$ be a set of $r$ disjoint pairs of $S$ ($1\le r\le\lfloor s/2\rfloor$) and let $S'$ be obtained by deleting one member of every pair of $M$ (the choice is arbitrary). Then*
$$W_1(\mu_S,\mu_{S'})\ \le\ \frac{\operatorname{cost}(M)}{s}\ +\ \operatorname{diam}(S)\,\frac{r\,(s-2r)}{s\,(s-r)}.$$
*In a full round ($r=\lfloor s/2\rfloor$) the second term vanishes for even $s$ and equals $\operatorname{diam}(S)\frac{s-1}{s(s+1)}\le\frac{\operatorname{diam}(S)}{s+1}$ for odd $s$.*

**Proof.** Let the pairs be $\{a_k,b_k\}$ with $b_k$ deleted, and let $U$ be the $s-2r$ unpaired points. Moving the mass $1/s$ of every $b_k$ to $a_k$ costs $\operatorname{cost}(M)/s$ and yields $\nu=\sum_k\frac2s\delta_{a_k}+\sum_{u\in U}\frac1s\delta_u$, so $W_1(\mu_S,\nu)\le\operatorname{cost}(M)/s$. The target $\mu_{S'}$ puts $1/(s-r)$ on each of the $s-r$ points of $S'$: each $a_k$ carries an excess $\frac2s-\frac1{s-r}=\frac{s-2r}{s(s-r)}\ge0$ and each $u\in U$ a deficit $\frac1{s-r}-\frac1s=\frac{r}{s(s-r)}$; both total $\frac{r(s-2r)}{s(s-r)}$. Transporting the excess onto the deficits moves this much mass over distances at most $\operatorname{diam}(S)$, so $W_1(\nu,\mu_{S'})\le\operatorname{diam}(S)\frac{r(s-2r)}{s(s-r)}$. The triangle inequality for $W_1$ concludes. For $r=\lfloor s/2\rfloor$: $s-2r=s\bmod2$, and for odd $s$, $r=\frac{s-1}2$, $s-r=\frac{s+1}2$. $\square$

### Theorem 7 (one MUS-CO round minimises the bound within the candidate graph — full rounds)
*In a full round the second term of Lemma 6 does not depend on $M$ (nor on which member of each pair is kept). Let $M^*_k$ be the matching computed by MUS-CO, a minimum-weight maximum-cardinality matching of the candidate graph $G_k(S)$ (Section 7). Then $M^*_k$ minimises the bound $B(M)=\operatorname{cost}(M)/s+\operatorname{diam}(S)\frac{(s\bmod2)(s-1)}{s(s+1)}$ over all full-round pair-thinning reductions of $S$ whose pairs lie in $G_k(S)$; with a complete candidate graph (`n_candidates` $\ge s-1$) it minimises $B$ over all full-round reductions, and for even $s$ it minimises $\operatorname{cost}(M)/s$ as stated in P5. Because the stable matching $M_g(S)$ is contained in $G_k(S)$, $\operatorname{cost}(M^*_k)\le\operatorname{cost}(M_g(S))$: on the same input set, the MUS-CO round bound never exceeds the MUS-CS round bound.*

*Proof.* The second term of Lemma 6 equals $\operatorname{diam}(S)\frac{(s\bmod 2)(s-1)}{s(s+1)}$ for every maximum-cardinality $M$, so $B$ is minimised by minimising $\operatorname{cost}(M)$ over the admissible matchings, which is what MUS-CO computes; $M_g(S)$ is admissible. $\square$

*Scope of the original statement.* P5 as first formulated ("one MUS-CO round minimises $\operatorname{cost}(M)/n$") holds for the complete-graph optimum; the frozen implementation guarantees it relative to $G_k(S)$ only. Section 7 quantifies the difference empirically.

*Correction for the partial final round.* When $r<\lfloor s/2\rfloor$, the bound of Lemma 6 is minimised by a **minimum-weight matching of cardinality exactly $r$**, whereas the prescribed rule thins the $r$ cheapest pairs of $M^*_k$. This rule satisfies $\operatorname{cost}\le\frac{r}{\lfloor s/2\rfloor}\operatorname{cost}(M^*_k)$ (the $r$ smallest of $\lfloor s/2\rfloor$ numbers have at most average size) but is **not guaranteed to minimise** the bound, so P5's optimality claim holds for full rounds only. (An exact alternative would solve the $r$-cardinality problem by adding $s-2r$ dummy vertices joined to all points at cost zero; it is not used, to keep the specified design.)

### Corollary 8 (across rounds)
*Let $N=S_0\supsetneq S_1\supsetneq\dots\supsetneq S_T=S$ be the coverage rounds, $s_{t-1}=|S_{t-1}|$, $M_t$ the thinned pairs of round $t$ and $r_t=|M_t|$. Then*
$$W_1(\mu_N,\mu_S)\ \le\ \sum_{t=1}^T\left[\frac{\operatorname{cost}(M_t)}{s_{t-1}}+\operatorname{diam}(S_{t-1})\,\frac{r_t\,(s_{t-1}-2r_t)}{s_{t-1}\,(s_{t-1}-r_t)}\right],$$
*by Lemma 6 and the triangle inequality. If all rounds are full and all $s_{t-1}$ are even (e.g. $n=m2^T$), the bound is $\sum_t\operatorname{cost}(M_t)/s_{t-1}$. The number of rounds is $T=\lceil\log_2(n/m)\rceil$ (each full round maps $s\mapsto\lceil s/2\rceil$).*

*Scope.* MUS-CO minimises each round's bound given the current set, over pair-thinnings inside the candidate graph (a greedy, round-wise minimisation of an upper bound); this does **not** imply that $S$ minimises $W_1(\mu_N,\mu_S)$ over all $m$-subsets. MUS-CS uses the stable (greedy) matching in each round, so on the same input set its round bound is never smaller than MUS-CO's; for metric costs the greedy matching can exceed the optimum by a factor growing like $s^{\log_2(3/2)}\approx s^{0.585}$ in the worst case \citep{reingold1981greedy}.

---

## 6. Time and memory complexity

Let $K$ be the length of the exact candidate prefixes (32 by default, $q_{\max}+16$ for HR), $k$ the MUS-CO candidate degree (`n_candidates`, default 10) and $s$ the current coverage-set size. Screening products are computed in row blocks of at most $2^{22}$ entries, so their memory is bounded independently of $n$.

| method | time | memory |
|---|---|---|
| exact prefixes ($A$ vs. $B$) | $O(\lvert A\rvert\lvert B\rvert d)$ (blocked products, exact recomputation of $O(\lvert A\rvert K)$ candidates; inconclusive rows recomputed exactly) | $O(\lvert A\rvert K)$ + one block |
| MUS-BS, Greedy-HR | prefixes $O(pnd)$; heap work $O((m+R)\log p)$ with $R\le pn$ rejections; at most one exact refill per minority point, $O(n(d+\log n))$ each. Worst case $O(pn(d+\log n))$, typical $O(pnd)$ | $O(pK+n)$ typical, $O(pn)$ worst case |
| MUS-BS, deferred acceptance (asymmetric) | distances $O(pnd)$; sorting $O(pn\log n+np\log p)$; at most $pn$ proposals (minority-proposing) | $O(pn)$ |
| MUS-BO | distances $O(pnd)$; rectangular assignment $O(m^2n)$ worst case | $O(mn)$ (dense cost matrix; guarded at $2.5\cdot10^8$ cells) |
| MUS-CS, one round | prefixes $O(s^2d)$; heap $O(s\log s)$ typical, $O(s^2(d+\log s))$ worst case with refills | $O(sK)$ |
| MUS-CO, one round | prefixes $O(s^2d)$; stable matching as for MUS-CS; at most 50 hot-started dual-simplex solves on $O(sk)$ candidate edges, each followed by odd-set separation (connected components plus at most $|C|-1$ maximum flows per fractional component $C$); fallback Edmonds blossom algorithm, $O(s^3)$ (\citealp{edmonds1965paths}; \citealp{galil1986efficient}) | $O(sk)$ plus LP workspace; $O(s+|E_k|)$ for the fallback |
| coverage arm, all rounds | sizes shrink geometrically ($s_t\le\lceil s_{t-1}/2\rceil$), so the total is at most about $4/3$ of the first round for $O(s^2)$ steps | as one round |

Measured runtimes are reported in `runtime_scaling.csv` and the key-findings summary.

---

## 7. Exactness of the MUS-CO matching (candidate graph)

Each MUS-CO round with current set $S$ ($s=|S|$) builds the **candidate graph** $G_k(S)=(S,E_k)$, where $E_k$ is the union of (i) the symmetric $k$-nearest-neighbour edges ($k=$ `n_candidates`, default 10; neighbours are read from exact prefixes sorted by $(d,\text{index})$, so exact duplicates and tied distances are resolved deterministically by index) and (ii) the edges of the stable roommates matching $M_g(S)$ of Theorem 2. Because $M_g(S)\subseteq E_k$ leaves at most one point unmatched, $G_k(S)$ always contains a matching of the maximum possible cardinality $\lfloor s/2\rfloor$. The round computes an optimal solution of
$$\min\Big\{\sum_{e\in E_k}d_e\,x_e:\ x(\delta(v))=1\ \ (v\in V),\ \ x\in\{0,1\}^{E_k}\Big\},$$
with $V=S$ for even $s$ and $V=S\cup\{\omega\}$ for odd $s$, where the dummy vertex $\omega$ is joined to every point at cost $0$; its partner is the point left unmatched, which is therefore chosen optimally.

**Deterministic solver rule.** (1) The LP relaxation ($x\ge0$) is solved by the HiGHS dual simplex \citep{huangfu2018parallelizing}, serially. While the LP optimum is fractional, violated odd-set inequalities $x(E(U))\le(|U|-1)/2$ are added — odd connected components of the support and, inside even components, odd minimum cuts of value $<1$ found with Gusfield's simplification of the Gomory--Hu procedure \citep{gomory1961multi}, i.e. Padberg--Rao separation \citep{padberg1982odd} — and the LP is re-solved from the previous basis. The odd-set inequalities are valid for the perfect-matching polytope \citep{edmonds1965maximum}, so an integral LP optimum is an optimal matching of $G_k(S)$; this is the cutting-plane approach of \citet{grotschel1985solving}. (2) If the LP is still fractional after 50 solves, if no violated odd set is found, or if HiGHS fails, the exact Edmonds blossom algorithm \citep{edmonds1965paths}, as implemented in NetworkX \citep[`min_weight_matching`;][]{hagberg2008exploring}, is run on the same candidate graph. Every step is a deterministic function of the input — there are no wall-clock limits — so the selected subset is reproducible even when tied distances (duplicated rows) admit several optimal matchings; the path taken is recorded per round (`rounds_[t]['solver']`). Both paths are exercised by the tests and return identical optimal costs. A plain HiGHS integer-programming formulation was tried first and abandoned: on a clustered 2000-point set its root node alone took 64 s and the whole call 917 s, and a node limit cannot bound root-node time.

**What is and is not guaranteed.** The matching is optimal among matchings whose pairs lie in $G_k(S)$. It is **not** guaranteed to be a minimum-weight matching of the complete graph on $S$: a complete-graph optimum may use a pair that is neither among the $k$ nearest neighbours of either endpoint nor in the stable matching. With `n_candidates` $\ge s-1$ the candidate graph is complete and the guarantee becomes the complete-graph one. *Runtime:* the cutting-plane path typically finishes in a few LP solves, but on clustered data the 50-solve cap is often reached and the pure-Python Edmonds fallback dominates. On the clustered 500-point set of `mus_co_k_sweep.csv` one $k=10$ round took 7.7 s; in `runtime_scaling.csv` (clustered 10-D data, loaded machine) a complete MUS-CO call took median 0.46 s at $n=500$ (range 0.30--7.79 s, 3 reps), 40.2 s at $n=1000$ (27.6--69.2 s, 3 reps) and 319 s at $n=2000$ (1 rep); larger sizes were not timed. The fallback's cost grows roughly cubically with $s$, so MUS-CO is by far the slowest of the four samplers.

**Empirical gap of the candidate graph** (`mus_co_k_sweep.csv`). On 14 uniform point sets ($n\in\{500,1000,2000,5000\}$, $d\in\{10,40\}$) the candidate-graph optimum exceeded the complete-graph optimum by on average 0.108% (max 0.194%) for $k=5$, 0.0125% (max 0.026%) for $k=10$ and 0.0006% (max 0.0043%; 13 sets) for $k=20$. On a clustered Gaussian-mixture set ($n=500$, $d=10$; the data of the runtime benchmark) the gaps were 1.10% ($k=5$), 0.96% ($k=10$) and 0.00% ($k=20$): on clustered data the default $k=10$ graph can miss optimal pairs that bridge clusters, so the default trades a gap of about 1% in the worst observed case for speed. No candidate graph left a point unmatched beyond parity (maximum 0; guaranteed by construction). The complete-graph optima were certified separately by an LP solver with odd-set cuts and column generation over all pairs (reduced costs $\ge-10^{-7}$), which is not part of the frozen module. Runtimes in the file refer to the integer-programming solver used at the time and to a loaded machine; they grow with $k$ (median 1.2 / 2.1 / 3.5 s per round for $k=5/10/20$).

---

## 8. Numerical verification (test_matchsampling.py; 289 tests, all passing)

| property | test(s) |
|---|---|
| stability checkers detect blocking pairs | `test_blocking_pair_checkers_detect_instability` |
| P1-HR: Greedy-HR = minority-proposing DA = majority-proposing DA, no blocking pairs, exact fullness (incl. ties, duplicates, $d=1$) | `test_hr_greedy_equals_both_da_directions_symmetric` (60 random instances), `test_hr_greedy_with_duplicates_and_d1` |
| P1-SR: greedy stable, = repeated MNN pairing, partial greedy = closest pairs | `test_roommates_greedy_is_stable_and_equals_mutual_nn` (40) |
| reference library `matching` \citep{wilde2020matching} (HospitalResident, both optimal sides; StableRoommates) | `test_hr_agrees_with_matching_library` (25), `test_roommates_greedy_agrees_with_matching_library` (25) |
| P2: same selected subset for both DA directions under random strict preferences; assignments differ in some instances | `test_selected_subset_invariant_between_da_directions_random_preferences` (200 instances), `test_asymmetric_sampler_direction_invariance` |
| P3: exact lexicographic form, sandwich, equality in general position; Mahalanobis metric | `test_ball_characterisation_boundary_stable` (30), `test_ball_characterisation_asymmetric_metric` |
| P4: MUS-BO cost = brute-force optimum over injections; $\min_S W_1$ by LP = cost$/m$; selected set attains it; stable cost $\ge$ optimal cost | `test_boundary_optimal_is_w1_optimal_bruteforce` (20) |
| MUS-CO matching: optimal on the candidate graph (= networkx Edmonds on the same graph, cardinality $\lfloor s/2\rfloor$); with a complete candidate graph = networkx complete-graph optimum and brute force ($s\le10$); never above the stable-matching cost; the LP path and the forced Edmonds path give identical costs; identical pairs on reruns; forced HiGHS failure falls back to Edmonds; determinism with duplicates | `test_min_weight_matching_vs_networkx_and_bruteforce` (30), `test_mus_co_round_cost_equals_networkx`, `test_min_weight_matching_solver_paths_agree`, `test_mus_co_duplicates_deterministic` |
| P5: $W_1(\mu_N,\mu_S)$ (exact LP) $\le$ Corollary 8 bound, for MUS-CS and MUS-CO | `test_coverage_w1_bound` (12) |
| exact output sizes ('auto', float, dict, $p=1$, $m\ge n$ no-op), minority untouched; degenerate inputs; determinism; keep rule; errors; Pipeline / clone / pandas | remaining tests |

---

## References

Citations use the keys of the CrossRef-verified `references.bib` of the project (natbib commands \citet/\citep/\citealp). Keys already in `references.bib`: `gale1962college`, `roth1984evolution`, `roth1986allocation`, `gale1985some`, `irving1985efficient`, `gusfield1989stable`, `roth1990two`, `eeckhout2000uniqueness`, `clark2006uniqueness`, `abraham2008stable`, `arkin2009geometric`, `shapley1971assignment`, `jonker1987shortest`, `crouse2016implementing`, `edmonds1965paths`, `edmonds1965maximum`, `galil1986efficient`, `reingold1981greedy`, `villani2009optimal`, `peyre2019computational`, `zhang2003knn`, `hagberg2008exploring`, `wilde2020matching`.

The following entries are cited here but are **not yet in `references.bib`**; their metadata were checked against CrossRef on 2026-11-15 (DOI lookups). They must be added to `references.bib` before compiling; the Birkhoff (1946) paper, which has no CrossRef record, is not cited — the Birkhoff--von Neumann theorem is cited through the verified von Neumann (1953) chapter and \citet{peyre2019computational}.

```bibtex
@article{mcvitie1970stable,
  author = {McVitie, D. G. and Wilson, L. B.},
  title = {Stable marriage assignment for unequal sets},
  journal = {BIT},
  volume = {10}, number = {3}, pages = {295--309}, year = {1970},
  doi = {10.1007/bf01934199}
}
@article{gomory1961multi,
  author = {Gomory, R. E. and Hu, T. C.},
  title = {Multi-Terminal Network Flows},
  journal = {Journal of the Society for Industrial and Applied Mathematics},
  volume = {9}, number = {4}, pages = {551--570}, year = {1961},
  doi = {10.1137/0109047}
}
@article{padberg1982odd,
  author = {Padberg, Manfred W. and Rao, M. R.},
  title = {Odd Minimum Cut-Sets and $b$-Matchings},
  journal = {Mathematics of Operations Research},
  volume = {7}, number = {1}, pages = {67--80}, year = {1982},
  doi = {10.1287/moor.7.1.67}
}
@article{grotschel1985solving,
  author = {Gr{\"o}tschel, M. and Holland, O.},
  title = {Solving matching problems with linear programming},
  journal = {Mathematical Programming},
  volume = {33}, number = {3}, pages = {243--259}, year = {1985},
  doi = {10.1007/bf01584376}
}
@article{huangfu2018parallelizing,
  author = {Huangfu, Q. and Hall, J. A. J.},
  title = {Parallelizing the dual revised simplex method},
  journal = {Mathematical Programming Computation},
  volume = {10}, number = {1}, pages = {119--142}, year = {2018},
  doi = {10.1007/s12532-017-0130-5}
}
@article{ledoit2004well,
  author = {Ledoit, Olivier and Wolf, Michael},
  title = {A well-conditioned estimator for large-dimensional covariance matrices},
  journal = {Journal of Multivariate Analysis},
  volume = {88}, number = {2}, pages = {365--411}, year = {2004},
  doi = {10.1016/s0047-259x(03)00096-4}
}
@incollection{vonneumann1953certain,
  author = {von Neumann, John},
  title = {A Certain Zero-sum Two-person Game Equivalent to the Optimal Assignment Problem},
  booktitle = {Contributions to the Theory of Games (AM-28), Volume II},
  editor = {Kuhn, H. W. and Tucker, A. W.},
  publisher = {Princeton University Press},
  pages = {5--12}, year = {1953},
  doi = {10.1515/9781400881970-002}
}
```
