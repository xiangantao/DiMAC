from pprint import pprint
import torch

actions = [
    [                  # batch 0
        [0.1, 0.2],    # agent 0
        [0.3, 0.4],    # agent 1
        [0.5, 0.6]     # agent 2
    ],
    [                  # batch 1
        [0.7, 0.8],    # agent 0
        [0.9, 1.0],    # agent 1
        [1.1, 1.2]     # agent 2
    ]
]
actions = torch.tensor(actions)

pprint(actions.shape)
pprint(actions)
print()


actions = actions.unsqueeze(1)
pprint(actions.shape)
pprint(actions)
print()

actions = actions.repeat(1, 3, 1, 1)
pprint(actions.shape)
pprint(actions)
print()

