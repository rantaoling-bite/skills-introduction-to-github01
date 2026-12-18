# Algorithm and implementation notes

## 1. Representation and notation

An RGB image is a map

\[
P : \{0,\ldots,2^q-1\}^2 \to \{0,\ldots,255\}^3 .
\]

The NEQR representation stores the 24 colour bits and the two `q`-bit coordinates in
separate registers. The implementation does not materialise the quantum state; it
applies the classical array maps that mirror the reversible stages. Let

* `w` be the block parameter, `0 <= w < q`,
* `G = 2^(q-w)`, `N_b = G^2`,
* `K` be a 16-byte key and `IV = SHA256(P)` a 32-byte public digest,
* `M = K || IV`.

## 2. DNA substitution

Table 1 of the manuscript maps pair values `00, 01, 10, 11` to bases
`A, C, G, T`. Encoding with rule `a` and decoding with rule `b` applies

\[
\sigma_{a,b}(v) = \pi_b^{-1}(\pi_a(v)), \qquad v \in \{0,1,2,3\},
\]

to each of the four two-bit pairs of a byte. The byte transform `A_{a,b}` is a
bijection on `{0,...,255}` with inverse `A_{b,a}`. In this implementation a 256-entry
lookup table is built for each call, so the image transform is one gather.

The legacy rules are worth remembering: `A_{1,8}` is bitwise complementation and
`A_{1,4}` is the affine map `v -> swap(v) XOR 2` on pairs. These identities make the
legacy non-injectivity argument exact.

## 3. Discrete-time quantum random walk

The walk evolves on a coin space and a cycle of `N_b` sites. With

\[
C(\theta) = \begin{pmatrix}\cos\theta & \sin\theta\\ \sin\theta & -\cos\theta\end{pmatrix},
\qquad
|\Psi_0\rangle \propto \left(\cos\phi\,|0\rangle + \sin\lambda\,|1\rangle\right)|x_0\rangle,
\]

and `x_0 = floor(N_b/2)`, the shift moves `|0>` to `x-1` and `|1>` to `x+1` modulo
`N_b`. After `T` steps the measured distribution is

\[
P(x) = |\langle x,0|\Psi_T\rangle|^2 + |\langle x,1|\Psi_T\rangle|^2.
\]

In the corrected scheme the distribution is **not** used as a ranking. Ranking a walk
from one site produces a permutation close to a cyclic shift because the support has
only `T+1` sites. Instead, the exact big-endian IEEE-754 byte image of `P` is serialised
and fed to a keyed Fisher–Yates shuffle.

## 4. Key schedule

All tags are ASCII and all unsigned integers are big-endian.

1. For `tag in {theta, phi, lambda, T}`:
   `u = int(SHA256(M || tag)[0:8])`.
2. `theta = 2*pi*u_theta/2^64`, `phi = u_phi*pi/(2*2^64)`,
   `lambda = u_lambda*pi/(2*2^64)`.
3. `T = max(20 + (u_T mod 200), G + 10)`.
4. `P <- qrw_distribution(N_b, theta, phi, lambda, T)`.
5. `seed <- M || "perm" || P.astype(">f8").tobytes()`.
6. `Pi <- FisherYates(seed, N_b)` with rejection sampling over
   `SHAKE-256(seed || counter)`.
7. `(r1,...,r6) <- 1 + (SHA256(M || "r")[j] mod 8)`, `j = 0,...,5`.
8. `K_img <- SHAKE-256(M || "kimg")` expanded to `2^(2q)*3` bytes and reshaped.

`Pi` is a source-to-destination map: source block `i` is moved to `Pi(i)`.

## 5. Encryption and decryption

Encryption applies five bijections:

\[
\begin{aligned}
I_2 &= A_{r_1,r_2}(P),\\
I_3 &= S_\Pi(I_2),\\
I_4 &= I_3 \oplus S_\Pi\!\left(A_{r_3,r_4}(K_{\mathrm{img}})\right),\\
C   &= A_{r_5,r_6}(I_4).
\end{aligned}
\]

Decryption reverses the order:

\[
\begin{aligned}
I_4 &= A_{r_6,r_5}(C),\\
I_3 &= I_4 \oplus S_\Pi\!\left(A_{r_3,r_4}(K_{\mathrm{img}})\right),\\
I_2 &= S_\Pi^{-1}(I_3),\\
P   &= A_{r_2,r_1}(I_2).
\end{aligned}
\]

The last line is accepted only when `SHA256(P) == IV`. The key image and the
permutation depend on `K` and `IV` only, so both sender and receiver regenerate them
without any intermediate image state. This is what removes the decryption ambiguity of
the legacy construction.

## 6. Why the legacy construction is not a cipher

The original pipeline computed

\[
C = A_{1,8}\!\left(P \oplus S_\Pi(A_{1,4}(P))\right).
\]

Since `A_{1,8}` is an involution, invertibility reduces to
`Phi(P) = P XOR S_Pi(A_{1,4}(P))`. If `Pi` contains a two-cycle on blocks `(b0, b1)`
and `A = A_{1,4}` is affine, then the two-block equations

\[
c_0 = u \oplus A(v), \qquad c_1 = v \oplus A(u)
\]

admit a free choice of `u`; setting
`v = A^{-1}(c_0 XOR u)` satisfies the second equation for every `u`. In the 4×4
counterexample each block has 48 free two-bit pairs, giving `4^48 = 2^96` plaintexts
with the same ciphertext. `qenc.legacy.build_counterexample` constructs and verifies
such a pair. The corrected scheme avoids this by replacing `S_Pi(A(P))` with a key
image.

## 7. Scope and limitations

* The digest is classical, and the key stream is a classical SHAKE expansion; the
  scheme is hybrid, not a fully unitary quantum cipher.
* The statistical security is carried by the key stream. The QRW-derived permutation
  contributes positional decorrelation; it is not a quantum advantage claim.
* A fixed IV makes the cipher deterministic, so a one-bit plaintext change affects only
  one byte. Binding the IV to `SHA256(P)` restores the reported differential sensitivity
  and provides tamper detection.
* No formal reduction or key-recovery bound is proved. The security discussion in the
  manuscript is scoped accordingly.
* The intermediate *Revision (3)* variant used fixed DNA rules and a key-only
  QRW-threshold mask. Its 24-bit extraction rule is not specified, and a key-only mask
  does not produce the reported plaintext-differential NPCR. This repository implements
  the corrected scheme described above; the legacy module is retained for the
  counterexample.
