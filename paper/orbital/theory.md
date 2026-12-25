# Angular momentum about a moving optimizer center

The central result for a momentum update in displacement units is

$$
M_{t+1}=q_t b_t\left(\beta_t M_t-\eta_t\,r_t\wedge g_t\right).
$$

Here the center is an exponential average **updated after the step**, $q_t$ is its retention coefficient, $b_t$ is the tangential gain, and weight decay is absent. The formula holds for any gradient vector, even a stochastic estimate. It separates the force torque, damping, the motion of the center and the explicit controller. Setting $q_t=b_t=1$ recovers the ordinary fixed-center heavy-ball law. A purely radial gain changes the next position and future torque but has no direct effect on this step's bivector.

The [Lean module](../../lean/CosmicLossGeometry/Orbital.lean) proves this identity as `ema_feedback`. The ledger below distinguishes the other verified statements from analytical consequences. All expressions here use real arithmetic. The numerical implementation skips or regularizes ill-conditioned divisions.

## Geometry and cost

For a parameter block $x$, reference $c$ and vector $v$, put $r=x-c$, $R=\|r\|$ and $r\wedge v=rv^\top-vr^\top$. This choice fixes signs. In two dimensions $M_{12}=r_1v_2-r_2v_1$. Expanding the sum of squared entries gives

$$
\begin{aligned}
2\mathcal J^2
&=\sum_{ij}(r_i v_j-v_i r_j)^2 \\
&=2\|r\|^2\|v\|^2-2(r^\top v)^2.
\end{aligned}
$$

For $R>0$ let $P=rr^\top/R^2$, with $P=0$ at zero. Write $v_r=Pv$ and $v_\perp=(I-P)v$. Orthogonality gives $\mathcal J=R\|v_\perp\|$ and $\|v\|^2=\|v_r\|^2+\|v_\perp\|^2$. Use the same decomposition for the gradient. Compute the projection by a dot product and scalar multiplication. Computing the tangential residual first avoids subtracting two nearly equal squares, although near collinearity its relative error can still be large. Neither matrix needs to exist in training. The cost per block is linear in coordinates, plus reductions and state for the center and optimizer. A scalar block has zero angular momentum. At $R=0$, $M=0$ for all velocities and there is no preferred axis.

## Dynamics with a moving reference

Take unit mass, absolute velocity $v=\dot x$, center velocity $s=\dot c$, gradient $g$ and damping $\gamma$. Under $\dot v=-g-\gamma v$, the product rule gives

$$
\dot M=(v-s)\wedge v+r\wedge(-g-\gamma v)
=-r\wedge g-\gamma M-s\wedge v.
$$

With relative velocity $u=v-s$, $N=r\wedge u$ instead satisfies

$$
\dot N=-r\wedge g-\gamma N-r\wedge(\gamma s+\dot s).
$$

Thus drag on absolute velocity matters even for a center moving at constant nonzero speed. Relative drag would remove the $\gamma s$ term. With a fixed center, a radial gradient cancels torque and $M(t)=\exp(-\int_0^t\gamma(z)\,dz)M(0)$ for integrable damping. In particular, starting at rest gives no angular motion under a central force without a perturbation. An isotropic quadratic started at rest cannot distinguish multiplicative tangential controllers.

In discrete time define $v'= \beta v-\eta g$, $x'=x+v'$, $s=c'-c$, $p=c-c_{\mathrm{prev}}$. Then $r'=r+v'-s$. The two transports differ exactly by which velocity enters the second slot.

$$
\begin{aligned}
M' &= \beta M-\eta\,r\wedge g-s\wedge v',\\
N' &= \beta N-\eta\,r\wedge g+r\wedge(\beta p-s), \qquad N=r\wedge(v-p).
\end{aligned}
$$

The cancellation is $v'\wedge v'=0$, or $(v'-s)\wedge(v'-s)=0$ for relative velocity. It depends on using the updated velocity in the drift. A jump of the running-best center is legitimate in these discrete equations even when the continuous derivatives fail to exist.

## What the controller changes

For a proposed displacement $u$, set $w=aPu+b(I-P)u$. Then

$$
r\wedge w=b\,r\wedge u,\qquad
\|w\|^2=a^2\|Pu\|^2+b^2\|(I-P)u\|^2.
$$

If $|a|,|b|\le B$, then $\|w\|\le B\|u\|$ even for state-dependent gains. This is a pointwise bound. A uniform Lipschitz bound on the state-dependent map would require additional assumptions. For a fixed proposal, the energy change equals $[(a^2-1)\|Pu\|^2+(b^2-1)\|(I-P)u\|^2]/2$. Positive gains preserve descent for $u=-\eta g$ with $\eta>0$, $g\ne0$. For an arbitrary momentum proposal, take $r=(1,0)$, $g=(1,1)$, $u=(-2,1)$, $a=1$ and $b=3$. Here $g^\top u=-1$ and $g^\top w=1$. A gain cap alone gives no universal descent guarantee.

For fixed gains the map is the symmetric operator $bI+(a-b)P$. It is exactly a two-eigenvalue preconditioner when applied directly to a gradient, and an anisotropic filter when applied to the entire heavy-ball proposal. The distinct hypothesis in the angular variant is that regulating $b$ with a history of $R\|u_\perp\|$ adds value beyond such filtering.

### Feasibility and the center

Write $j=R\|u_\perp\|$. On a valid step, let $T\ge0$ be a requested magnitude, $G\ge1$ the gain cap and $\lambda\in[0,1]$ the strength. Ignoring underflow, the blended gain and the controlled magnitude are

$$
b=1-\lambda+\lambda\min(G,T/j),\qquad
j_{\mathrm{ctrl}}=(1-\lambda)j+\lambda\min(Gj,T).
$$

A hard target is attained at full strength only if $j>0$ and $T\le Gj$. With $j=0$, multiplication cannot generate a direction. Initializing a budget from the first valid proposal avoids an arbitrary preferred direction. A fixed scalar budget still permits changes of plane. For example, $e_1\wedge e_2$ and $e_1\wedge e_3$ have equal magnitude and distinct entries. In contrast, restoring a specified $M_0$ at $r\ne0$ requires $r$ to lie in its plane when $M_0$ is a nonzero simple bivector. Multiplication by $r$ then forces $w_\perp=-M_0r/R^2$. The remaining radial component is free.

For successive valid steps without clipping, the decaying budget $T_t=\rho B_{t-1}$ gives $B_t=(1-\lambda_t)j_t+\lambda_t\rho B_{t-1}$, where $B_t$ records the realized magnitude. At full strength this erases dependence on the current proposal magnitude after initialization. The adaptive target $T_t=(1-\rho)j_t+\rho B_{t-1}$ instead gives

$$
B_t=(1-\lambda_t\rho)j_t+\lambda_t\rho B_{t-1}.
$$

Thus the adaptive rule is exactly exponential smoothing of the **scalar angular magnitude** when the cap is inactive, with an effective retention $\lambda_t\rho$. In this regime two constant settings with the same product induce the same tangential correction for identical proposals and initial budgets. Clipping, a separate radial gain and invalid steps can limit this equivalence. It motivates a smoothing control and avoiding redundant hyperparameter comparisons.

For $x'=x+w$ and $c'=qc+(1-q)x'$, we have $r'=q(r+w)$. Hence $r'\wedge w=q\,r\wedge w$, which gives the opening recurrence for $u=\beta v-\eta g$. In particular a perfectly realized target measured **before center transport** becomes $qT$ after transport. For a fixed center and central force, $b\beta=1$ offsets damping on nondegenerate steps. For a post-step EMA, the corresponding condition is $qb\beta=1$. For positive $q,\beta$ this is infeasible if the effective cap $1+\lambda(G-1)$ is smaller than $1/(q\beta)$. Polyak averaging of all iterates including the initialization uses $q_t=(t+1)/(t+2)$ under zero-based indexing.

### AdamW, units and metric

Write $D=\mathrm{diag}(\sqrt{\hat s}+\epsilon)$, $z=-\hat m$ and $F_r$ for the controller. For normalized units, the three proposal placements yield

| Placement | Corrected direction $d$ before the outer step size |
|---|---|
| Pre-scaling | $D^{-1}F_r(z)$ |
| Post-scaling | $F_r(D^{-1}z)$ |
| Frozen Adam metric | $D^{-1/2} F_{D^{1/2}r}(D^{-1/2}z)$ |

The metric choice measures $\mathcal J_D^2=(r^\top D r)(u^\top D u)-(r^\top D u)^2$ for $u=D^{-1}z$. Its Euclidean gain bound in transformed coordinates is a $D$-norm bound in original coordinates. A varying $D$ changes the measurement at every step. It supplies no conserved quantity across those changes. Pre-scaling control acts on a momentum covector identified with a vector in the chosen coordinates. A diagonal divisor generally changes both angles and update magnitudes, so controlling $r\wedge z$ does not constrain $r\wedge D^{-1}z$ by equality. At zero strength all three formulas reduce to $D^{-1}z$.

Take $x'=(1-\eta\omega)x+\eta d$ with decoupled weight decay $\omega$, and use the same post-step EMA. Writing $\Delta=x'-x$ gives

$$
r'\wedge\Delta=q\,r\wedge\Delta
=q\eta\left[r\wedge d-\omega\,r\wedge c\right].
$$

Decay is radial around the origin. An offset center can create torque from decay alone. At $c=0$ the direct decay torque vanishes but future radii still change. With $\omega=0$ and post-scaling regulation in normalized units, a target $T$ achieved on $d$ yields $q\eta T$ on the true displacement. Displacement units include $\eta$ before regulation instead, so falling learning rates can make a persistent target infeasible. In both conventions the stored budget refers to the proposal in the selected coordinates, before the center update and excluding weight decay. The heavy-ball recurrence does not describe Adam's moment evolution.

## Rotation, integration and effective potentials

Let $e=r/R$ and $f=u_\perp/\|u_\perp\|$ when both exist. The generator $K=fe^\top-ef^\top$ satisfies $Ke=f$, $Kf=-e$. For $u=pe+tf$, $t>0$, the Cayley update takes $(p,t)$ to

$$
(Cp-St,\ Sp+Ct),\quad C=\frac{1-\alpha^2}{1+\alpha^2},\quad S=\frac{2\alpha}{1+\alpha^2}.
$$

Since $C^2+S^2=1$, speed is unchanged. The signed coefficient of $e\wedge f$ changes from $Rt$ to $R(Sp+Ct)$. For example, $\alpha=1$ sends a purely tangential velocity to a radial one. When $p,t$ are both nonzero, the rotation coincides on this particular input with gains $a=C-St/p$ and $b=C+Sp/t$. These can be negative or unbounded. A rotational control and bounded nonnegative gains therefore differ even in the same plane. Applying the same rotation to $r$ and $u$ in their own plane preserves the full bivector, since the plane determinant is one. A general simultaneous orthogonal change of coordinates instead carries $M$ to $QMQ^\top$ and preserves $\mathcal J$.

More generally, for scalar coefficients $(A,B,C,D)$, the coupled map $(r',v')=(Ar+Bv,Cr+Dv)$ gives $M'=(AD-BC)M$. In this family determinant one is necessary and sufficient whenever $M\ne0$. This includes a radial kick and a free drift separately. Their kick–drift–kick composition therefore preserves angular momentum for central forces with no step-size restriction on the **identity**. Two exterior damping factors $\sqrt{\beta}$ give $\beta M$. Symplecticity and stability are separate questions. In particular arbitrary state-dependent coefficients with determinant one in the displayed two-by-two map need not have a symplectic derivative.

A check on stability is the isotropic quadratic $V(R)=\kappa R^2/2$, $\kappa>0$. Undamped velocity Verlet in each coordinate has matrix

$$
\begin{pmatrix}
1-h^2\kappa/2 & h\\
-h\kappa(1-h^2\kappa/4) & 1-h^2\kappa/2
\end{pmatrix}.
$$

Its determinant is one and its trace is $2-h^2\kappa$. For $0<h^2\kappa<4$ it preserves the positive quadratic $\|v\|^2+\kappa(1-h^2\kappa/4)\|r\|^2$ by direct multiplication. At $h^2\kappa=4$ there is a Jordan shear. Above it there is an eigenvalue with magnitude greater than one. In all three cases the angular identity holds. For a diagonal anisotropic quadratic the torque entry $-(r\wedge g)_{ij}=(\kappa_i-\kappa_j)r_ir_j$ already varies with the coordinate pair, even before any control.

For smooth motion about a fixed center and $R>0$, $\dot R=e^\top v$ and $\ddot R=e^\top\dot v+\mathcal J^2/R^3$. With an undamped central potential $V(R)$, $\mathcal J$ is constant and

$$
\ddot R=-\partial_R\left[V(R)+\frac{\mathcal J^2}{2R^2}\right],\qquad
E=\tfrac12\dot R^2+V(R)+\frac{\mathcal J^2}{2R^2}.
$$

The derivative of $E$ vanishes by substitution. A positive fixed $\mathcal J$ and a potential bounded below near zero exclude $R=0$ at finite energy. With drag $\dot E=-\gamma\|v\|^2$, and with torque the time-dependent $\mathcal J$ cannot be treated as a fixed constant in a one-dimensional potential. Neither a generic network loss nor an adaptive moving reference supplies those central-force assumptions.

Two examples clarify the exploration hypothesis. On the isotropic quadratic the radial minimum of the effective potential is $R^4=\mathcal J^2/\kappa$ for nonzero $\mathcal J$. On $V(R)=(R^2-a^2)^2$ with $a>0$, a circular orbit requires $4R^4(R^2-a^2)=\mathcal J^2$, hence $R>a$. Angular travel can come at a persistent loss penalty even on a ring of minima. For a discrete tangential step at a fixed center, $\|r+w_\perp\|^2=R^2+\|w_\perp\|^2$. A straight tangential step also moves off the minimizing ring. On a generic valley the tangent to a sphere about $c$ need not be tangent to a loss level set. In fact the first-order loss change for a tangential step is $g_\perp^\top w_\perp$ and can have either sign. At a stationary saddle with zero momentum and no weight decay or noise, no multiplicative controller here can create a nonzero proposal. Tests of escape must specify perturbations or stochastic gradients.

### Necessary decay

If $\|v_t\|^2\le B$ and $\mathcal J_t^2\ge m>0$ with $B>0$, then $R_t^2\ge m/B$. Thus convergence to the chosen center at bounded speed forces $\mathcal J_t\to0$. More broadly, convergence of the iterates themselves implies vanishing successive displacements, so any bounded center sequence gives vanishing displacement-based angular momentum. These are necessary conditions. Even $\mathcal J_t=0$ throughout permits purely radial divergence. Neither an annealed gain nor a declining normalized budget alone proves convergence.

## Dependence on coordinates and blocks

- Translating $x$ and $c$ equally preserves $r$. Translation equivariance of the entire run additionally requires the transformed objective and center rule to commute with the shift. Initialization, EMA and Polyak references do so. An origin center, shrinkage toward zero or a secant trust radius depending on $\|x\|$ may break it.
- Under an orthogonal transformation $Q$ of a block the radial projection and scalar gains commute with $Q$ if all state and scalar rules transform consistently. The coordinatewise second moment of Adam generally loses this symmetry under a dense rotation. Permutations within a block are orthogonal and simply permute the Adam states. Random axes must also be permuted to compare individual paths.
- Under a diagonal reparameterization $x'=Sx$, motions transform by $S$ and gradients by $S^{-\top}$. Each transported bivector entry scales by $S_{ii}S_{jj}$. For the positive ReLU symmetry $(W_1,W_2)\mapsto(kW_1,W_2/k)$, entries within the first layer scale by $k^2$, those within the second by $k^{-2}$, and cross-layer entries are unchanged. The represented function can stay fixed while the Euclidean budget changes. A covariant metric must obey $D'=S^{-\top}DS^{-1}$ to compensate exactly. Adam's gradient RMS scales as $1/|S_{ii}|$ before the additive epsilon, so this condition fails in general.
- Tensor-wise budgets ignore cross-tensor entries of $M$. For two scalar blocks with $r=(1,0)$, $v=(0,1)$, both local magnitudes vanish but the joint magnitude is one. Grouping changes the hypothesis being tested. The block choice must be held fixed in paired comparisons.

## What the experiments can establish

| Question | Discriminating comparison | Reason for caution |
|---|---|---|
| Can angular control increase useful exploration? | Compare path length within a fixed low-loss band on the ring and curved valleys against a step-length matched baseline. | Long orbits outside the band can be costly oscillations. |
| Does it improve stability? | Perturb learning rate and conditioning, retaining failed seeds. | A conserved bivector is compatible with unstable Verlet dynamics. |
| Does it regularize training? | Compare held-out accuracy at matched tuning cost, including center tracking, gain-only and equal-norm controls. | Parameter norms and sharpness can change under function-preserving rescaling. |
| Does adaptive control add information? | Compare a bounded secant response with fixed gains and preconditioning. | A directional secant alone cannot estimate a full condition number. |
| Does the center matter? | Repeat shifted objectives and consistently transformed initial states. | An oracle center is a synthetic diagnostic. |

These hypotheses concern outcomes of experiments. The identities do not establish generalization, global convergence, or an advantage over ordinary momentum.

## Verification ledger

Run `lake build` from `lean/` using the committed toolchain and manifest. The aggregate module imports `CosmicLossGeometry.Orbital`. Each name below is a public theorem in that namespace. The supporting entrywise lemma is `wedge_apply`.

| Proven result | Names |
|---|---|
| Antisymmetry, degeneracy and translation | `wedge_skew`, `collinear`, `translation` |
| Central integration, damping and coupled determinant | `radial_impulse`, `drift`, `damping`, `central_leapfrog`, `coupled_map` |
| Discrete torque with absolute and relative motion | `heavy_ball`, `central_heavy_ball`, `moving_center`, `relative_step` |
| Gram identity and positivity | `frobenius_identity`, `angularSq_nonneg` |
| Coordinate action, orthogonal invariance, quarter-turn counterexample | `wedge_transform`, `angularSq_orthogonal`, `norm_insufficient` |
| Reconstruction, orthogonality and tangential magnitude | `reconstruct`, `tangent_orthogonal`, `components_orthogonal`, `angularSq_tangential` |
| Controlled bivector, post-step EMA recurrence, energy and norm bound | `controlled_wedge`, `ema_feedback`, `controlled_energy`, `gain_bound` |
| Obstruction and decay of squared magnitude at the center | `speed_bound`, `radius_floor`, `decay_at_center` |
| Continuous absolute and relative laws given coordinate derivatives | `absolute_torque`, `relative_torque` |

The AdamW and weight-decay formulas, feasibility cases, velocity-only rotation formulas, Verlet stability calculation, effective potential analysis and parameterization examples above are analytical deductions outside the new formal statements. The formal proofs concern real-valued vector operations. Floating-point behavior, checkpointing and statistical claims require separate tests.
