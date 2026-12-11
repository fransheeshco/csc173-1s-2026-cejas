# Ask, Verify, Teach: Deep RL

Pair number:  · Partner 1: **Nasayao, Kim (2023-0002, ChatGPT)** · Partner 2: **Cejas, Francis (2023-1209, Gemini)** · Partner 3 (group of 3 only): **N/A**

## Warm-up (each partner, before comparing)

**Partner 1**

- **W1.** The agent gets feedback in the form of rewards or penalties, which helps it improve through trial and error.
- **W2.** My guess is γ ≈ 0.5.
- **W3.** I would walk through the middle because I am less likely to slip into the cliff when I am farther away from it.

**Partner 2**

- **W1.** It gets feedback through a reward or penalty signal that reinforces its decisions.
- **W2.** My guess is γ ≈ 8.
- **W3.** I would take the longer path through the middle because staying farther from the cliff reduces the risk of a 10% slip pushing the agent off the edge.

## Station A (Partner 1)

**Explore**

- **A1 (slide 5).** In our slide 5 demo run, the robot first reached the trophy in episode 5. By episode 26, it had reached the trophy in 10 of the last 10 episodes. Its final route took 16 steps.
- **A2 (slide 6).** The demo follows S₀ → A₀ → R₁ → S₁ → A₁ → R₂ → S₂ → A₂ → R₃ → S₃ → A₃ → R₄ → S₄ → A₄ → R₅ → S₅.

  | Current state | Action | Reward | Next state |
  |---|---|---:|---|
  | S₀, level start | A₀, Right | R₁ = 0 | S₁, enemy ahead |
  | S₁, enemy ahead | A₁, Jump | R₂ = +1 | S₂, coin above |
  | S₂, coin above | A₂, Jump | R₃ = +5 | S₃, pipe ahead |
  | S₃, pipe ahead | A₃, Right | R₄ = 0 | S₄, flag in sight |
  | S₄, flag in sight | A₄, Right | R₅ = +10 | S₅, episode ends |

  Total undiscounted reward = **16**.
- **A3 (slide 8).** The break-even point is γ = (2/10)^(1/9) ≈ **0.836**. At γ = 0.8, the snack is worth 2.00 and the feast is worth 1.34. At γ = 0.9, the snack stays at 2.00 and the feast rises to 3.87.

**Verify**

- ✅ **Markov property and γ.** Slides 7–8 support ChatGPT’s explanation. A state is Markov when it contains enough information to predict the next outcome given an action. A current activity can omit relevant information such as how much a person slept. A larger γ gives the delayed treat in the analogy more weight.
- ✅ **Return notation.** Slide 7 shows that Rₜ₊ₖ₊₁ is the reward k + 1 steps ahead and γᵏ is its discount weight. The first reward has weight γ⁰ = 1.
- ✅ **Discounted return.** Using slide 6’s rewards and slide 7’s formula gives G₀ = 0 + 0.9(1) + 0.9²(5) + 0.9³(0) + 0.9⁴(10) = **11.511**.

**Summary (3 bullets)**

- An agent learns through trial and error and uses rewards to adjust its behavior.
- The agent observes the current state, takes an action, then receives a reward and the next state.
- A Markov decision process describes how the agent interacts with its environment. The discount factor γ controls how much future rewards count.

**Quiz question for Partner 2:** What value changes how the agent weighs immediate rewards against delayed rewards?

## Station B (Partner 2)

**Explore**

- **B1 (slide 11).** In our slide 11 sampling run, the deterministic policy returned Right 100 times and Up 0 times. With π(Right | s₅) = 0.7, the first batch of 100 gave Right 65 and Up 35. The second batch added Right 68 and Up 32, for cumulative totals of Right 133 (66.5%) and Up 67 (33.5%) after 200 samples.
- **B2 (slide 11).** The deterministic policy shows one Right arrow. At π(Right | s₅) = 0.5, the Right and Up arrows have equal weight (Right 53, Up 47 in 100 draws). At 1.0, only the Right arrow remains (Right 100, Up 0).
- **B3 (slide 12).** The cell next to the trophy has value −1 and the starting cell has value −7. In this maze, a value of −8 corresponds to eight step costs of −1 under the displayed policy.

**Verify**

- ✅ **State value versus action value.** Slide 12 defines Vπ(s) as the expected return from s while following π. Qπ(s, a) conditions on choosing a first, then following π. Q gives a score for each action directly. A one-step lookahead with V also needs the reward and transition model, or another way to evaluate action outcomes.
- ✅ **Expected sample count.** On slide 11, 100 × 0.7 = **70 Right actions on average**. The recorded 65/100 and 133/200 are consistent with sampling variation.
- ❌ **Tied action values.** Gemini treated tied estimates as proof that the actions were equally optimal. On slide 22, both displayed Q-values at s₃ are 0.0, so either is a valid greedy choice for that table. The tie establishes equality of the displayed estimates. V(s) alone gives no action ranking, and tie-breaking depends on the policy implementation.

**Summary (3 bullets)**

- A policy may pick the same action every time or sample from a distribution. Sample frequencies can differ from the probabilities.
- State values measure expected return from a state, while action values measure expected return conditional on the first action.
- Bellman updates use the immediate reward and discounted next-state value to refine estimates. A greedy policy chooses a highest-valued action.

**Quiz question for Partner 1:** Why does the agent change its mind?

## Station C (Partner 1)

**Explore**

- **C1 (slide 16).** In our slide 16 run from s₈, 94 out of 100 attempts went Right as intended. From s₃, the average reward was −0.93 because the intended Right action hits a wall and costs −1.
- **C2 (slide 18).** With γ = 0.9 and all future values set to zero, the four action values from s₈ are:

  | Action | Weighted immediate rewards | Q(s₈, a) |
  |---|---|---:|
  | Right | 0.90 × 10 + 0.05 × 0 + 0.05 × 0 | 9.00 |
  | Up | 0.90 × 0 + 0.05 × 0 + 0.05 × 10 | 0.50 |
  | Left | 0.90 × 0 + 0.05 × 0 + 0.05 × 10 | 0.50 |
  | Down | 0.90 × (−1) + (0.10/3) × (0 + 0 + 10) | −0.57 |

- **C3 (slide 19).** At γ = 0.9 and 10% slip, the converged values were V(s₁) = 6.96, V(s₅) = 8.68, and V(s₈) = 9.78. After s₆ became a cliff, V(s₃) = 4.67 and the arrow at s₃ pointed Left.

**Verify**

- ❌ **Four Q-values.** ChatGPT counted a wall among the slip outcomes for Right, Up, and Left. Slide 18 splits the 10% slip chance among the other valid neighboring squares, giving **9.00, 0.50, 0.50, −0.57**, respectively. Its Down result agreed after rounding.
- ✅ **Cliff policy.** Slides 16 and 19 support the prediction that the best action at s₃ changes from Down to Left once s₆ becomes a cliff. Intended Down reaches the cliff with probability 0.90 and earns −10. After convergence, Q(s₃, Left) ≈ 4.666 and Q(s₃, Down) ≈ −8.370.
- ❌ **Cliff slip probability.** The Station C draft records a separate AI estimate of 3.3% for slipping into the cliff when choosing Left at s₃. The slide’s rule gives **10%**, since s₆ is the only other valid neighbor.
- ✅ **Goal reward and terminal value.** Slide 18’s calculation uses +10 on entry to s₉ and 0 for future value because the episode ends. That interpretation matches the calculation despite the inconsistent “V(s₉) = 10” label.

**Summary (3 bullets)**

- A longer route can be better if a slip on the shortcut could send the agent into a cliff.
- Each move’s value weighs its possible outcomes, including the immediate reward and what the agent can earn from the next square.
- A policy tells the agent which move to choose from any square, even after a slip takes it off course.

**Quiz question for Partner 2:** In Grid World, when is it better to take a longer path than a shorter one?

## Station D (Partner 2)

**Explore**

- **D1 (slide 22).** The greedy policy is s₁ → Left, s₂ → Right, s₃ → either, and s₄ → Left. Both actions at s₃ have Q = 0.0.
- **D2 (slide 23).** A 100 × 100 grid with four actions needs **40,000 Q-values**, or about 156.3 KiB as 32-bit floats. An 84 × 84 grayscale screen with 256 levels has exactly 256^7056 possibilities, about **3.48 × 10^16,992**. The demo displays 10^16,992 using the floor of the base-10 exponent.
- **D3 (slide 24).** The critic (value network) outputs a single value estimate. The actor (policy network) outputs a probability for each action.
- **D4 (slide 27).** The highlighted actor–critic algorithms are **PPO, DDPG, and SAC**.

**Verify**

- ❌ **DQN and REINFORCE.** Slides 26–27 support that standard DQN selects among discrete actions, replay reuses past transitions, target networks make the training targets change more slowly, and REINFORCE’s full episodic returns contribute to high gradient variance. Gemini’s claim that maximizing Q over continuous actions is computationally impossible is too broad. Standard DQN enumerates a finite set of action outputs, while continuous actions require a different way to select or optimize actions.
- ✅ **Grayscale image count.** 7,056 × log₁₀(256) ≈ 16,992.5412, so Gemini’s 10^16,993 is correct when rounding to the nearest power of ten. Slide 23’s demo floors the exponent to 16,992. The speaker-note estimate of 10^16,991 is inconsistent with the calculation.
- ✅ **Combining a policy and a value function.** Slides 24, 26 and 27 support Gemini’s description of an actor learning a policy and a critic estimating value to guide policy updates. PPO, DDPG and SAC combine those roles with different update rules.
- ✅ **Robot-arm example.** Slide 27 supports SAC as a reasonable choice for continuous robotic control and explicitly lists robotic-arm control under DDPG. The slide gives use cases rather than a performance ranking.

**Summary (3 bullets)**

- Neural networks can approximate Q-values from high-dimensional inputs and share what they learn across similar screens.
- DQN uses experience replay and a separate target network to stabilize training.
- An actor–critic agent learns a policy and a value estimate together. The critic’s estimate guides the actor’s updates.

**Quiz question for Partner 1:** Does convergence take a long time to happen?

## Teach-backs

We completed all four teach-backs in class. For each station, the listener checked a claim against the slides and answered the quiz. Francis (FC) listened for A and C, and Kim (KN) listened for B and D. The table gives the slide checks and verified quiz answers.

| Station | Claim checked against the slides | Slide | Claim check | Listener’s initials | Quiz answer | Answer check |
|---|---|---:|:---:|---|---|:---:|
| A | Increasing γ from 0.8 to 0.9 raises the feast’s return from 1.34 to 3.87. The snack stays at 2.00. | 8 | ✅ | FC | The discount factor γ. | ✅ |
| B | A policy can favor actions with higher expected return. Changing γ can change which reward is worth more. | 8, 12 | ✅ | KN | The discount factor γ changes how much the delayed feast is worth. At γ = 0.8, the feast is worth 1.34, so the agent takes the snack worth 2. At γ = 0.9, the feast is worth 3.87, so the agent waits. (Slide 8) | ✅ |
| C | When s₆ becomes a cliff, the greedy arrow at s₃ changes from Down to Left and the converged value drops to 4.67. | 19 | ✅ | FC | Take the longer route when the lower risk of a −10 cliff penalty makes its expected return higher. | ✅ |
| D | In the actor–critic demo, the critic gives one value estimate and the actor gives action probabilities. | 24 | ✅ | KN | In the small Grid World demo, convergence takes 15 sweeps at γ = 0.9 and 10% slip, or 17 with the cliff enabled. The demo stops when the values change by about 0.0001 or less per sweep. Larger problems can take more sweeps. (Slide 19) | ✅ |

## Catch the AI

**Prompt (ChatGPT, Station C, AI log entry 4)**

> Grid World: 3×3 grid, states s₁ to s₉ in rows (s₁ s₂ s₃ / s₄ s₅ s₆ / s₇ s₈ s₉). s₉ is the goal: entering it gives +10 and the episode ends. Moving off the grid gives −1 and the agent stays. Other moves give 0. Each action goes as intended with probability 0.9; the other 0.1 is shared equally among the other neighbouring squares. γ = 0.9, and all V values are currently 0. Compute Q(s₈, a) for a = Right, Up, Left and Down. Show every term.

**What the AI said.** The log records that ChatGPT split slips across three directions, including walls, and got Right **8.967**, Up **0.300**, Left **0.300**, and Down **−0.567**.

**Why it’s wrong (slide 18).** The AI counted walls as places the agent could slip. The demo only lets it slip into neighboring squares. For example, when the agent tries to go Up, it has a 5% chance of slipping into the goal and earning +10. That makes Up worth **0.50** instead of **0.30**. Left is also worth **0.50**, Right is worth **9.00**, and Down stays at **−0.57** when rounded.

## Exit ticket (each partner alone, no AI)

**Partner 1**

- **E1.** The four parts are the current state, the action, the reward, and the next state. The reward is the agent’s only learning signal.
- **E2.** The delayed reward is worth less. 10 × 0.9³ = 7.29, which is less than 8.
- **E3.** The agent took the longer route because a single slip into the cliff would cost 10 points.
- **E4.** There are too many possible pixel screens to store in a Q-table. A neural network estimates how good each action is from the current screen.

**Partner 2**

- **E1.** The four components of the loop are state (sₜ), action (aₜ), reward (rₜ₊₁), and next state (sₜ₊₁). Only the reward signal teaches the agent, guiding it toward behaviors that accumulate the highest total reward over time.
- **E2.** +8 immediately is worth more than waiting three steps for +10, because 10 × 0.9³ = 7.29 < 8.
- **E3.** Even though the cliff path is shorter, the risk of a random slip causing a −10 penalty and ending the run lowers its expected value, making the safer detour the better policy.
- **E4.** A Q-table becomes impossibly large for high-dimensional Atari pixel inputs and fails to share knowledge across similar screens. A deep neural network estimates Q(s, a) from visual inputs and can generalize across similar screens.

## Quiz answers

- **Station A.** The discount factor γ. A higher γ gives delayed rewards more weight.
- **Station B.** The discount factor γ changes how much the delayed feast is worth. At γ = 0.8, the feast is worth 1.34, so the agent takes the snack worth 2. At γ = 0.9, the feast is worth 3.87, so the agent waits. (Slide 8)
- **Station C.** Take the longer path when avoiding the cliff gives a higher expected return. The lower chance of a −10 penalty can be worth the extra steps.
- **Station D.** In the small Grid World demo, convergence takes 15 sweeps at γ = 0.9 and 10% slip, or 17 with the cliff enabled. The demo stops when the values change by about 0.0001 or less per sweep. Larger problems can take more sweeps. (Slide 19)
