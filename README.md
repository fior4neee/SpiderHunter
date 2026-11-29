# SpiderHunter
## Abstract

Language models perform well on established text-to-SQL benchmarks, but on Spider 2.0, whose tasks come from enterprise data workflows over large and unfamiliar databases, existing methods solve only a small fraction of tasks. This thesis investigates whether explicit long-term memory, rule-based verification and reinforcement learning improve an open-weight model on this benchmark. It presents SpiderHunter, an agent and training pipeline that extends Spider- Agent with agent-managed memory and context tools, a staged rollout in which the agent explores the database, plans and then answers, rule-based checks that validate the plan against the schema and the observed data and inspect the result, and Group Relative Policy Optimisation (GRPO) of a low-rank adapter on Qwen3.8-27B.

SpiderHunter was developed in two iterations. The first follows the staged memory curriculum of AgeMem: the agent explores the database and stores what it learns before it is asked to solve the task. The second replaces the intermediate stage with a planning stage, in which the agent submits a plan that is validated before it writes the final query from its memory and the plan alone. The code is available at https://github.com/fior4neee/SpiderHunter/tree/main.

On 71 Spider 2.0-Lite tasks from databases unseen in training, the unmodified Spider-Agent with the same model solves 45.4% of attempts, the SpiderHunter agent 43.3% and the trained agent 42.6%; none of the differences is significant. Because the unmodified agent reaches a similar accuracy, the rise over the accuracy previously reported for open models cannot be attributed to the method. An analysis of the agents’ trajectories shows that the memory scaffold tripled the number of steps per attempt without reducing the work needed once the question was known, and an analysis of training identifies why reinforcement learning did not help: the final stage replayed answers derived in
the stage before it, the gradient fell mainly on terminating and memory actions, the memory reward tracked task ease rather than memory quality, and about 40% of tasks gave no learning signal. A redesigned second iteration removes the first two problems without loss of success rate, but repeated training on five tasks did not improve accuracy even on those tasks. At this scale, added agent structure and reinforcement learning do not improve a capable base model, and gains on Spider 2.0 should be measured against the same model without the method.

Keywords: LLMs, artificial intelligence, AI Agents, Reinforcement Learning, GRPO

## Contact
Email: twtvfiorainyt@gmail.com
