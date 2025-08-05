import torch

class Server:
    def __init__(self, model):
        self.global_model = model

    def aggregate(self, client_models):
        new_state_dict = self.global_model.state_dict()
        for key in new_state_dict.keys():
            new_state_dict[key] = torch.stack([client.state_dict()[key] for client in client_models], 0).mean(0)
        self.global_model.load_state_dict(new_state_dict)

    def get_global_model(self):
        return self.global_model
