# Seeing groups is an optimization problem

*How a textbook operations-research model explains what people see in three moving dots and in a flock of birds, what its dual variables mean, and where it fails the same way people do.*

---

## The puzzle

Watch a flock of starlings and you don't see five hundred birds. You see *a flock*, and maybe a few stragglers peeling off. Watch three dots drift around a circle and within a few seconds you'll say "those two are moving together, that one's doing its own thing."

You can't do this for free. Attention and working memory are limited: people keep track of only a handful of independently moving things at once. Grouping is how you get around that limit. Instead of tracking every object, you track a few *groups* and describe each object relative to its group.

That gives a trade-off:

- **Fewer groups** are cheaper to keep in mind.
- **More groups** describe the scene more accurately.

A trade-off like that is an optimization problem. This post:

1. writes it down as a classic integer program;
2. reads off what its *dual* and its *sensitivity analysis* say about perception;
3. tests it on human data from a motion-perception experiment;
4. uses it to predict when people should see a flock split apart.

---

## Part 1: The model

### Every object needs an explanation

Here is the idea in one sentence:

> Every object must be explained by some group, each group costs something to keep, and explaining an object by a group it doesn't really belong to costs something too.

To make that concrete, each group is *anchored* on one of the objects, its **representative**. Every other object is explained by pointing to a representative. If the object moves like its representative, the explanation is cheap. If it doesn't, the explanation is expensive.

Write $c_{ij} \ge 0$ for the **mismatch** between object $i$ and object $j$: how badly $j$'s behavior describes $i$'s, with $c_{ii} = 0$. The decisions are:

- $y_j \in \{0,1\}$: is object $j$ open as a representative (the anchor of a group)?
- $x_{ij} \in [0,1]$: is object $i$ explained by representative $j$?

The model solves

$$
\begin{aligned}
\min_{x,\,y}\quad & \underbrace{\sum_{i}\sum_{j} c_{ij}\,x_{ij}}_{\text{mismatch}} \;+\; \underbrace{\lambda \sum_j y_j}_{\text{price of the groups}} \\
\text{s.t.}\quad & \textstyle\sum_j x_{ij} = 1 \quad \forall i \\
& x_{ij} \le y_j \quad \forall i, j \\
& y_j \in \{0,1\},\quad x_{ij} \ge 0 .
\end{aligned}
\tag{P}
$$

- The first constraint says **every object is explained**.
- The second says **only by an open representative**.

The number $\lambda$ is the **price of a group**: how much mismatch one group is worth. It is the model's only knob.

Operations researchers will recognize (P) as **uncapacitated facility location**. You choose which warehouses to open (each has a fixed cost) and which warehouse serves each customer (shipping cost depends on distance). Here the warehouses are groups, the customers are objects, and the shipping cost is mismatch.

Two remarks:

- **Only $y$ needs to be integer.** Once you know which representatives are open, every object simply picks its cheapest one. So some optimal solution always has $x_{ij} \in \{0,1\}$, and $x$ can be continuous.
- **It is fast in practice.** For 50 birds (50 binaries, 2,500 continuous variables), Gurobi solves (P) to proven optimality in about 15 milliseconds.

![Three panels showing the same 14 dots grouped three ways. At λ = 1.5 there are 5 groups, including two lone dots with their own groups. At λ = 8 there are 3 groups that match the three visible clusters. At λ = 25 there are 2 groups, with the top cluster merged into the right one.](media/toy_facility.png)

*The same 14 dots solved at three prices, using squared distance as the mismatch. Ringed dots are representatives; lines show which representative explains each dot. Cheap groups (left): stray dots get their own group. A moderate price (middle): the three clusters you probably see. Expensive groups (right): two clusters merge and the model accepts the long, costly lines.*

### A price or a budget?

There are two natural ways to say "memory is limited":

- a **budget**: you can keep at most $K$ groups;
- a **price**: every group costs $\lambda$, and you pay as you go.

Our model (P) uses a price. To compare the two, write $D(K)$ for the best mismatch achievable with at most $K$ groups. That is (P) without the price term, plus the constraint $\sum_j y_j \le K$. For every count $K$, the cheapest way to use exactly that many groups costs $D(K) + \lambda K$, so a priced observer simply picks the count that minimizes it:

$$
K^\star(\lambda) \;=\; \arg\min_{K}\ \bigl[\,D(K) + \lambda K\,\bigr].
$$

![Line chart of cost against number of groups K. A dashed line, mismatch only, falls steeply from K = 1 to K = 3 and then flattens. Three solid lines add λK for λ = 1.5, 8 and 25; their minima are at K = 5, 3 and 2 respectively.](media/toy_tradeoff.png)

*Cost against number of groups for the 14 dots above. The dashed curve is the best possible mismatch with $K$ groups, $D(K)$. Each solid curve adds the price of the groups; the circled minimum is the count the model picks. Raising the price tilts the curves up and moves the minimum left.*

**Sensitivity analysis: how robust is a percept?** This is the same question as asking how far a cost coefficient in an LP can move before the optimal basis changes. Here the coefficient is $\lambda$. A count $K$ stays optimal for a whole *interval* of prices:

$$
\max_{r > K} \frac{D(K) - D(r)}{r - K} \;\le\; \lambda \;\le\; \min_{r < K} \frac{D(r) - D(K)}{K - r}.
$$

- **The left end** is the largest saving per extra group you could still get by adding groups. Below it, adding groups pays.
- **The right end** is the smallest extra mismatch per group you'd pay by removing groups. Above it, removing groups pays.

In the toy example, 3 groups is optimal for every $\lambda$ between about 3 and 20. That's a robust percept: it barely depends on how much the observer values memory. A narrow interval means an ambiguous scene, where a small change in attention or effort should flip what you see. In Part 2 we test exactly this against people's confidence.

**A price can't produce every count a budget can.** Picture the points $(K, D(K))$. Minimizing $D(K) + \lambda K$ means sliding a line of slope $-\lambda$ up from below until it touches a point. That line can only ever touch points on the *lower convex hull*. If some $D(K)$ sits above the hull (adding the $K$-th group helps less than adding the next one), no price selects it, even though a budget of exactly $K$ would. In our flock simulations this happens in **9% of moments** (104 of 1,196): some count between 2 and 7 is reachable with a budget but not with any price. That makes it a possible experimental test of whether memory behaves like a price or like a budget.

### What does each object cost? (the LP dual)

Relax $y_j \in \{0,1\}$ to $0 \le y_j \le 1$ and take the dual of the resulting linear program. With a multiplier $\alpha_i$ on "object $i$ is explained", it becomes:

$$
\begin{aligned}
\max_{\alpha}\quad & \sum_i \alpha_i \\
\text{s.t.}\quad & \sum_i \max\bigl(0,\ \alpha_i - c_{ij}\bigr) \;\le\; \lambda \qquad \forall j .
\end{aligned}
\tag{D}
$$

There is one constraint for every candidate representative $j$. This has a lovely reading.

- **$\alpha_i$ is what it costs to explain object $i$**, its *dual price*.
- If $i$ were explained by $j$ instead, it would save $\alpha_i - c_{ij}$, which it would be willing to put toward opening $j$.
- **A new group opens when the objects it would serve can jointly pay for it.** The total savings reach $\lambda$.
- By complementary slackness, an object that is alone in its group pays the whole price: $\alpha_i = \lambda$.

**This is where the size effect comes from.** Suppose $m$ objects are each about $d$ away from the representative that explains them now, and close to each other. Opening a group among them saves each one about $d$, so the dual constraint fails, and a new group opens, roughly when

$$
m \cdot d \;>\; \lambda .
$$

**A bigger splinter is worth separating at a smaller distance.** A lone object has to be $m$ times farther away than a cluster of $m$ before it earns its own group. That is the model's main prediction, and we'll see it in flocks.

For these problems the LP relaxation is almost always already integral (Part 3). So these dual prices describe the actual grouping, not just an approximation of it.

---

## Part 2: Three dots on a circle

### The experiment

Yang, Bill, Drugowitsch and Gershman (2021) showed people three colored dots moving around a circle for 4 seconds. The dots' motions were built from hidden shared sources, in one of four **structures**:

![Animation of four scenes, each with three colored dots moving around a circle. Lines between dots show how their motions are coupled. Independent has no lines. Global has three equal thick lines. Clustered has one thick line between two dots. Hierarchical has one thick line between two dots and thin lines from both of them to the third.](media/yang_structures.gif)

*One real trial of each structure. Lines show how the dots' motions were generated (participants never see them): a thick line means two dots share most of their motion, a thin line a weaker shared part. Paired dots don't have to be near each other: grouping here is entirely by motion.*

- **I, independent:** each dot wanders on its own.
- **G, global:** all three move almost rigidly together.
- **C, clustered:** two dots move as a pair; the third is independent.
- **H, hierarchical:** all three drift together, *and* two are locked even more tightly. Think of a pair of birds inside a flock.

After each trial, participants clicked one of four icons (I, G, C or H). Twelve people each did 200 trials. A second experiment morphed C into H, adding more and more shared motion between the pair and the third dot, and asked only "C or H?". Every dot has the same average speed in every condition. **The only information is in which dots move together.**

**The question:** can a model that only trades groups against mismatch reproduce how often people get each structure right, which structures they confuse, and how their answers shift along the morph *without being refit*?

### Mismatch for dots

At every frame, each dot's velocity changes a little. Part of the change is predictable (velocities drift back toward zero); the rest is a random "kick" from the hidden sources. Dots that share a source get *the same kicks*. With $e_{t,i}$ the kick to dot $i$ at frame $t$ (its *innovation*),

$$
c_{ij} \;=\; \frac{1}{T}\sum_{t=1}^{T} \bigl(e_{t,i} - e_{t,j}\bigr)^2 ,
$$

scaled so that independent dots have $c_{ij} \approx 2$. Dots that move as one have $c_{ij} \approx 0$.

### One level of groups isn't enough

On three dots, (P) can report "three separate dots" (I), "one group" (G), or "a pair plus a loner" (C). It can never report H. H isn't a *partition* of the dots. It's a *hierarchy*: a group (the pair) nested inside a bigger group (everything). A flat model fit to people's choices does far *worse than guessing*: it gives almost zero probability to the 23% of trials where people answered H (log-likelihood −16,531, vs. −3,327 for uniform guessing).

### Two levels of groups

Stack the same idea twice:

- each dot is explained through a **group** representative $j$;
- each group is explained through a **supergroup** representative $k$;
- every group costs the same price $\lambda$, at either level.

Level-2 mismatch is discounted by a factor $r < 1$, because a supergroup asks for looser coupling than a group. Writing $u_{ijk}=1$ when dot $i$ is explained along the path $i \to j \to k$ (dot, group, supergroup):

$$
\begin{aligned}
\min\quad & \sum_{i,j,k} \bigl(c_{ij} + r\,c_{jk}\bigr)\,u_{ijk} \;+\; \lambda \Bigl(\sum_j y_j \;+\; \sum_k w_k\Bigr) \\
\text{s.t.}\quad & \textstyle\sum_{j,k} u_{ijk} = 1 \\
& u_{ijk} \le z_{jk} \\
& \textstyle\sum_k z_{jk} = y_j \\
& z_{jk} \le w_k,\quad w_k \le y_k,\quad z_{kk} \ge w_k \\
& y, w \in \{0,1\},\quad u, z \ge 0 .
\end{aligned}
\tag{P2}
$$

Here $y_j = 1$ opens a group anchored on dot $j$, $w_k = 1$ opens a supergroup anchored on group $k$, and $z_{jk} = 1$ puts group $j$ inside supergroup $k$. In order, the constraints say:

1. every dot is explained;
2. only along an open group-to-supergroup link;
3. every open group sits in exactly one supergroup;
4. supergroups are anchored on open groups, and contain their own anchor.

This is a **two-level (hierarchical) facility location** problem. The four structures are four shapes its optimal solution can take:

| optimal solution | structure reported |
|---|---|
| three supergroups (nothing shared) | I |
| one group containing everything | G |
| a pair and a loner, in separate supergroups | C |
| a pair and a loner, in the same supergroup | H |

Flat facility location is the special case where supergroup links cost as much as joining the group outright ($r$ large).

With three dots there are only 31 possible configurations, so we solve by listing them all. As a check, we solved (P2) with Gurobi on all 2,400 trials. It picked the same structure every time, and the optimal costs matched to within the solver's optimality tolerance.

**From costs to choices.** People aren't perfectly consistent: they gave the same answer on only 65% of scenes they saw twice. So the model chooses structure $s$ with probability

$$
P(s) \;\propto\; \exp\!\bigl(-F_s / T\bigr),
$$

where $F_s$ is the optimal cost among solutions of type $s$ and $T$ sets how noisy the choice is. The three parameters ($\lambda$, $r$, $T$) were fit by maximum likelihood to Experiment 1 only. The fitted values are $\lambda = 0.45$ and $r = 0.5$.

*Why one price?* We first gave groups and supergroups separate prices. That fit Experiment 1 only 2.7 log-likelihood units better and predicted Experiment 2 *worse*. The simpler model is the better one.

### Result 1: accuracy and confusions

![Two 4 by 4 heat maps side by side, rows are the true structure and columns the reported structure. Participants on the left: diagonal 0.71, 0.83, 0.64, 0.43. Model on the right: diagonal 0.65, 0.66, 0.65, 0.30. The largest off-diagonal entry for the model is H reported as G, 0.48; for participants it is H reported as C, 0.29.](media/facility_exp1_confusion.png)

*Each row is one true structure; the row shows how often it was reported as each of the four (rows sum to 1). A perfect observer would have 1s on the diagonal. Left: people. Right: the model.*

**If the model is right**, you'd expect the same diagonal (accuracy per structure) and the same pattern off the diagonal (the same mistakes).

**What it shows:**

- **I and C are captured well:** 65% vs. 71% for people on independent scenes, 65% vs. 64% on clustered ones.
- **Some characteristic mistakes are reproduced.** People sometimes see a pair in independent dots (I→C, 17%); so does the model (25%). By chance, two independent dots sometimes move alike for a few seconds.
- **H is the hardest structure for both** (people 43%, model 30%).
- **But they fail differently.** The model mostly calls H scenes "global" (48% vs. 22% for people). People split their errors between G and C.

Overall the model explains people's choices much better than chance (log-likelihood −2,332 vs. −3,327). It also beats our earlier model, a sparse decomposition of the motion covariance (−2,455), with just one more parameter.

### Result 2: predicting a new experiment

![Line chart of the probability of reporting hierarchical against the global share of the shared motion, from 0 (pure C) to 0.75 (the H of Experiment 1). Participants, with error bars, are flat at about 0.32 up to 0.35 and then rise to 0.70. The model, dashed, rises steadily from 0.23 to 0.61.](media/facility_exp2_psychometric.png)

*Experiment 2. Going right, the third dot shares more of its motion with the pair, morphing a clustered scene into a hierarchical one. The model's curve is a prediction: no parameters were refit.*

**If the model is right**, both curves should rise, since more shared motion means more evidence for a supergroup.

**What it shows:** the model predicts the rise and gets the middle right. It's too shallow at both ends: it says H too rarely for pure C scenes (0.23 vs. 0.32) and for full H scenes (0.61 vs. 0.70). Still, this prediction (log-likelihood −754) is the best of every model we tried, including the earlier sparse model (−757) and the two-price version (−761).

### Sensitivity analysis: are the parameters pinned down?

![Heat map of Experiment 1 log-likelihood over the price per group λ (x) and the discount on supergroup mismatch r (y). A single bright peak sits at λ = 0.45, r = 0.5, inside a small contour 20 log-likelihood units below the best; the fit falls off steeply in every direction.](media/yang_surface.png)

*How well each combination of the two parameters explains people's choices (0 = best). The white contour marks fits within 20 log-likelihood units of the best; the ring marks the fitted values.*

**The question:** is the fit a fluke of one parameter setting, or is it well determined?

**What it shows:**

- **The fit is well determined.** It has one peak, and the good region is small: $\lambda \approx 0.38$–$0.53$, $r \approx 0.45$–$0.65$.
- **Both ingredients are needed.** Free groups ($\lambda = 0$) lose 669 log-likelihood units. Supergroups that ask for as tight a coupling as groups ($r = 1$) lose 188.
- **People's hierarchies are real but loose:** a supergroup link costs about half as much mismatch as group membership.

### Why does the model call hierarchy "global"? (a price map)

Take the *average* scene of each true structure and ask which structure is optimal at each combination of parameters:

![Four panels, one per true structure, each a map over the price λ (x) and the supergroup discount r (y), colored by which structure is optimal for the average scene of that type. Average independent scene: independent at low prices, global at high prices. Average global scene: global everywhere. Average clustered scene: clustered over most of the map, hierarchical when r is small. Average hierarchical scene: hierarchical only in a narrow wedge with r below 0.5 and λ below about 0.5; global at the fitted parameters.](media/yang_pricemap.png)

*Each panel is a phase diagram for one kind of scene: color shows which structure the model would report. The white dot is the fitted parameters.*

At the fitted parameters, the average I, G and C scenes land in the correct region. **The average H scene does not**: it lands just inside "global". Hierarchy is optimal only in a narrow wedge that needs looser supergroups than the data support overall.

The numbers show why. In the average H scene, the pair's mismatch is 0.03, and the third dot's mismatch to the pair is 0.53.

- **G** puts everything in one group: one group plus one supergroup, $2\lambda$. The third dot pays its full mismatch, 0.53.
- **H** gives the third dot its own group inside the shared supergroup: $3\lambda$. Its mismatch is discounted to $r \times 0.53 \approx 0.27$.
- **C** separates the third dot completely: $4\lambda$, but no level-2 mismatch at all.

H saves about 0.27 over G but pays one extra $\lambda$, so it needs $\lambda < 0.27$. At such low prices, though, C is cheaper still: it pays one more $\lambda$ to remove the remaining 0.27. So at $r = 0.5$, H is never optimal for the *average* H scene. The model's single best answer is H only on individual scenes where chance makes the pair especially tight or the third dot especially coupled. At the fitted parameters that never happens on any trial; all of its H reports come from choice noise.

**This is the model's main failure, and the sensitivity analysis explains it without simulating any noise.** A hierarchy sits between two cheaper explanations: one more group (C) or one fewer (G). It only wins in a sliver of parameter space.

### Does the model know when a scene is ambiguous?

Sensitivity analysis gives every trial a natural score for **how clear-cut the scene is**. Ask: if this observer cared a little more or a little less about memory, would the model's answer change? On some trials you could move the price a lot and the answer would stay the same. On others, a tiny nudge flips it. It's like a margin of victory: a landslide vs. a close race. Formally, it's how far $\lambda$ can move before the percept changes.

If people's percepts work like the model's, clear-cut scenes should be the ones people agree with the model on, feel confident about, and answer quickly. The model was never fit to confidence or response time.

![Three line charts against how clear-cut the scene is for the model, from borderline to clear-cut, in five equal groups of trials. Left: the probability that the person reports the model's percept rises from 0.21 to 0.81. Middle: the probability of high confidence rises from 0.54 to 0.70. Right: median response time falls from 1.79 s to 1.37 s.](media/yang_robustness.png)

*The 2,400 trials sorted into five equal groups, from borderline (a small change in $\lambda$ would flip the model's answer) to clear-cut (it would take a large change). Bars: 68% bootstrap intervals.*

**What it shows:**

- **Agreement:** people report the model's percept on 21% of the most borderline trials and 81% of the most clear-cut.
- **Confidence:** high-confidence reports rise from 54% to 70%.
- **Speed:** median response time falls from 1.79 s to 1.37 s.
- **It isn't a side effect of which structure is shown or who is responding.** The pattern holds within each structure the model reports. Within each participant and structure, the link with confidence is positive in 32 of 36 cases.

So the price interval from Part 1 isn't just a bookkeeping device. When the model's answer is a close call, people find the scene hard too.

---

## Part 3: When does a flock split?

### The question

Flocks of starlings, schools of fish, and simulated "boids" all do the same thing: a flock is one object until, suddenly, it isn't. A predator cuts through, or one bird startles, and pieces break off.

We call each piece a **splinter**: a set of birds that ends up cut off from the main flock, with no chain of nearby birds linking it back. A startled bird that flies off and stays off is a splinter of size 1. A predator that slices 11 birds off the side makes a splinter of size 11.

**The question:** once a splinter has broken away, does an observer see it as its own group? And does that depend on how big it is?

**The prediction**, from $m \cdot d > \lambda$: **big splinters should be seen as separate even when groups are expensive. Lone birds should be absorbed back into the flock unless groups are cheap.**

### The setup

We simulated 50-bird flocks with the classic boids rules (align with neighbors, stay close, don't collide) in three kinds of scenes:

- a **predator** flies through;
- one bird is **startled** and darts away;
- the birds fly with a lot of random steering (**free** flight).

That gave 52 runs and 87 splinters: 31 lone birds, 21 small groups (2–9 birds), and 35 large ones (10 or more).

Every half second, the observer looks at the last second of motion and solves (P) on all 50 birds. The mismatch combines how far apart two birds are and how differently they move:

$$
c_{ij} \;=\; \frac{1}{|W|}\sum_{t \in W}\left[\frac{g_{ij}(t)^2}{\sigma_p^2} + \frac{\lVert v_i(t) - v_j(t)\rVert^2}{\sigma_v^2}\right],
$$

with $W$ the last second of frames, $v$ velocities, and scales $\sigma_p = \sigma_v = 2$. The position term $g_{ij}$ needs explaining.

![Animation with two panels of a 50-bird flock. Left: birds colored by the group they end up in. Right: the model's perceived groups, drawn as shaded regions with an arrow for each group's average motion. A predator, marked with an x, passes through, and the flock breaks into three groups; the perceived groups split along with it.](media/boids_split.gif)

*A predator (×) passes through a flock. Left: birds colored by the group they end up in (known only after the fact). Right: the model's perceived groups at each moment, drawn as shaded regions with an arrow for each group's average motion.*

### A lesson about what "close" means

Our first version measured position mismatch as straight-line distance. It kept **cutting perfectly continuous flocks in half**, even with no gap anywhere.

The reason: explaining a long flock with one representative makes every bird at the far ends "far away", and with enough birds that adds up to more than the price of a second group. It has nothing to do with the flock splitting; it's just big.

You see one flock because there's *no gap*: you can hop from bird to bird without a big jump. So we use exactly that, the largest single hop you'd need to get from $i$ to $j$ by hopping between birds:

$$
g_{ij} \;=\; \min_{\text{paths } i = k_0, k_1, \dots, k_m = j}\ \ \max_{\ell}\ \bigl\lVert p_{k_\ell} - p_{k_{\ell+1}} \bigr\rVert .
$$

This is the *minimax path* distance. It equals the longest edge on the path between $i$ and $j$ in a minimum spanning tree, and a Floyd–Warshall pass with "max" in place of "+" computes it.

![Two panels of the same stretched flock plus a small detached splinter, colored by distance to a representative bird in the middle of the flock. With straight-line distance, birds at the ends of the flock look as far away as the detached splinter. With largest-hop distance, the whole flock is uniformly close and only the splinter is far.](media/gap_distance.png)

*The same birds, colored by distance to the ringed representative. Straight-line distance (left) makes the ends of the flock look as far as the detached splinter. Largest-hop distance (right) makes the whole connected flock close and only the splinter far.*

With straight-line distance, 87% of moments cut a connected flock into two sizeable groups (at $\lambda = 32$); with hop distance, 3%. The optimization didn't need an extra rule. It needed the right notion of similarity.

### Formulation matters: strong vs. weak

There are two textbook ways to write "only open representatives can explain":

- **strong:** $x_{ij} \le y_j$ for every pair ($N^2$ constraints);
- **weak:** $\sum_i x_{ij} \le N\,y_j$ ($N$ constraints).

Both give the same integer solutions, but their LP relaxations differ enormously. We solved 897 flock problems (13 runs, every window, three prices) both ways:

| price λ | strong LP already integral | strong LP gap | weak LP gap | MILP time, strong | MILP time, weak | branch-and-bound nodes, weak |
|---|---|---|---|---|---|---|
| 2 | 94% | 0.01% | 92% | 14 ms | 123 ms | 1.0 |
| 8 | 97% | < 0.01% | 79% | 15 ms | 143 ms | 2.5 |
| 32 | 100% | 0% | 55% | 16 ms | 99 ms | 75 |

*"LP gap" = how far below the true optimum the LP relaxation's value lies.*

- **The strong formulation's LP relaxation is almost always the answer itself.** Gurobi solves every one at the root node, without branching.
- **The weak one's relaxation is far too optimistic.** It is 8–10× slower and needs branching, especially at high prices.
- **This is what makes a real-time version possible.** A 50-bird percept solves in about 15 ms, so the observer can keep up with a live flock.
- **It is also why the dual prices of Part 1 are meaningful here:** when the LP is integral, its dual prices the actual grouping.

### Sensitivity over time and price

The model gives a whole trade-off curve at every moment, not just one answer. So we can map the optimal number of groups over **time** and **price** at once:

![Two heat maps with time on the x-axis and price per group λ on a log scale on the y-axis, colored by the optimal number of groups. Left, a predator passes at 3 s: one group everywhere before about 4.5 s, then a burst of many groups at low prices around 5 to 7 s, settling to 3 groups across a wide band of prices. Right, one bird startles at 3 s: one group at high prices throughout, 2 groups in a band of prices that widens just after the startle and narrows again as the bird rejoins.](media/boids_phase.png)

*Each column is one moment; each row is one price. Color is the number of groups the model would see. The white horizontal line is $\lambda = 8$, used in the animations. The dashed line is the event.*

**How to read it.** A tall band of one color means a robust percept: observers with very different memory prices would agree. Thin slivers mean an ambiguous moment.

- **Predator (left).** After the attack, the flock goes through a brief stretch where the answer depends strongly on the price (many colors stacked between 5 and 7 s). It then settles into 3 groups over a wide range of prices, which is where it ends up.
- **Startle (right).** The lone bird earns its own group only when groups are cheap enough. The band of prices where "2 groups" wins widens right after the startle, while the bird is far away, and shrinks as it drifts back.

### Watching the dual prices

The dual price $\alpha_i$ from Part 1, what it costs to explain bird $i$, is a map of *where the tension is* in a flock:

![Three snapshots of a flock at 2.0 s, 4.8 s and 8.2 s, each bird colored by its dual price on a scale from 0 to 8. At 2.0 s all birds are pale (cheap). At 4.8 s, mid-split, the birds along the seam where the flock is tearing are darker. At 8.2 s the flock is in three groups and the darkest birds are two stragglers between groups.](media/boids_duals.png)

*Birds colored by their dual price at $\lambda = 8$, before, during and after a predator attack. Mid-split (center), the expensive birds sit along the seam where the flock is tearing apart. Afterwards (right), the most expensive birds are stragglers between groups.*

And for a single startled bird:

![Line chart of dual price against time. The other 49 birds stay near 0.5 throughout. The startled bird's dual price jumps after the startle at 3 s, reaches exactly λ = 8 at about 3.9 s, stays pinned at 8 while it has its own perceived group (shaded, about 3.7 to 9.9 s), then falls back toward 4 as it rejoins the flock.](media/boids_dual_trace.png)

*What it costs to explain the startled bird (orange) vs. everyone else (blue). Shaded: the model gives the bird its own group.*

This is complementary slackness you can see.

1. After the startle, the bird becomes expensive to explain.
2. Its price rises until it hits $\lambda$, the price of a group.
3. It then stays pinned at exactly $\lambda$ for as long as it has its own group: a bird alone in its group pays the full price.
4. When it drifts back, its price drops below $\lambda$, and it is reabsorbed into the flock.

### Result: bigger splinters are seen more easily

![Three scatter panels, one per position scale σp = 1, 2 and 4. Each dot is one splinter: x is its size in birds (log scale), y is the highest price at which the model still sees it as its own group, from never to 64. Lone birds spread low, with medians at 16, 4 and 2 in the three panels. Splinters of 2 to 9 and of 10 or more birds cluster at the top, with medians at 64 in every panel.](media/boids_threshold.png)

*Each dot is one splinter, after it has physically broken away. The x-axis is its size. The y-axis is how expensive groups can get before the model stops seeing it as a separate group ("never" = not seen even at the cheapest price). Black bars are medians. The middle panel is the model used throughout; the outer panels weight position twice as much (left) or half as much (right) relative to velocity.*

**What to expect if the prediction holds:** dots rising from left to right. Lone birds should sit low (seen only when groups are cheap), big splinters high (seen even when groups are expensive).

**What it shows:**

- **The rise is clear.** In the main model (middle), lone birds are seen as separate up to a median price of 4. Splinters of 2 or more birds are seen up to the top of the range (64).
- **There is spread among lone birds.** About a quarter are seen at every price: those that flew far and fast. A handful are never seen: those that stayed near the flock.
- **The ordering survives the sensitivity check.** Whether position counts for more or less than velocity (left and right panels), lone birds sit lowest. Only the overall level shifts.

This is a **prediction, not yet a fit to people.** It is directly testable: show people these flocks and ask what groups they see. That is the next step.

---

## What we learned

1. **Grouping can be written as a classic optimization problem.** Every object is explained by a group, groups cost something, and mismatch costs something. The number of groups isn't fixed in advance; it falls out of the balance.
2. **The price of a group is the model's exchange rate between memory and accuracy.** Its sensitivity analysis (the interval of prices that give the same answer) measures how robust a percept is, and that robustness predicts people's agreement, confidence and speed. A price can only produce counts on the convex hull of $D(K)$, which separates it from a hard budget.
3. **The dual explains the size effect.** Each object has a price, the cost of explaining it. A new group forms when its members can jointly pay for it, so big splinters split off sooner than lone stragglers.
4. **Hierarchy needs a second level, but not a second price.** A flat model can't say "a pair inside a group". Two-level facility location with one price per group can, with three parameters. It explains people's choices in the three-dot task better than our earlier model and predicts a second experiment best.
5. **The failures are informative.** The price map shows why the model calls hierarchy "global": a hierarchy is squeezed between two cheaper explanations, one group more and one group fewer.
6. **What counts as "similar" matters as much as the optimization.** Hop distance instead of straight-line distance fixed flocks being split for no reason, with no extra rules.

### Limitations

- The flock predictions are not yet tested against people.
- The three-dot model still underestimates how often people say H, and its single best answer is never H.
- The model groups around a representative *object* rather than a group average. That keeps the problem small enough to solve exactly. A group-average version would be closer to k-means, which is much harder to solve exactly at 50 objects. For squared-distance mismatch, the best representative costs at most twice as much as the group average, so the two versions can't differ wildly.
- Groups are formed from velocity as well as position, so the model can occasionally make groups whose birds are interleaved in space. It's not clear people ever see those.

### What's next

**A grouping error during tracking.** The cleanest next test uses Bill, Pailian, Gershman and Drugowitsch (2020, *PNAS*). It uses the same kind of stimuli as the three-dot task, but people track 3 of 7 dots and then click on them. Their trial-level data are public. When a distractor shares a motion group with a target, people click it by mistake far more often. In the counter-rotating condition, that distractor is clicked on 13% of trials, against 3% for the others (computed from the public data, 20 participants). With independent motion, mistakes are spread evenly. Facility location predicts this directly: a target and a distractor explained by the same representative become hard to tell apart. Testing it needs a rule for turning groups into clicks, which is the next modeling step.

**Other kinds of grouping.** The same objective covers grouping by similarity. Just add feature differences (color, size, orientation) to $c_{ij}$. Classic dot-lattice experiments (Kubovy and colleagues) found two clean laws:

- the odds of seeing a lattice organized one way depend only on the *ratio* of dot spacings (the "pure distance law");
- proximity and similarity *add* in log-odds.

A quick check suggests that the model, read out with the same probabilistic choice rule as in Part 2, reproduces both, if distances are measured relative to the nearest dot spacing. Grouping by good continuation and closure is a poor fit for representatives. Those are chains and cycles, better posed as shortest-path or spanning-tree problems.

---

*Data: Yang, S., Bill, J., Drugowitsch, J., & Gershman, S. J. (2021). Human visual motion perception shows hallmarks of Bayesian structural inference. Scientific Reports, 11, 3714. Bill, J., Pailian, H., Gershman, S. J., & Drugowitsch, J. (2020). Hierarchical structure is employed by humans during visual motion perception. PNAS, 117, 24581. Code: the model in `src/Grouping.jl`, one script per experiment in `experiments/`, figures in `figures/`. Regenerate the media with `docs/tutorial/make_media.sh`.*
