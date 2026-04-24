import os
import sys
from collections import OrderedDict

import torch
import torch.nn as nn
from torch_geometric.nn import GATConv, global_mean_pool


class PsPPO(nn.Module):
    """
    The neural network for the PS-PPO algorithm using GAT.
    """
    def __init__(self,
                 state_size,
                 action_size,
                 masking_value,
                 train_params):
        """
        :param state_size: Dictionary containing shapes of graph features and custom features
        :param action_size: The number of available actions
        :param train_params: Parameters to influence training
        """

        super(PsPPO, self).__init__()
        self.state_size = state_size
        self.action_size = action_size
        self.masking_value = masking_value
        self.activation = train_params.activation
        self.softmax = nn.Softmax(dim=-1)
        self.evaluation_mode = train_params.evaluation_mode
        self.recurrent_linear_size = train_params.linear_size
        self.is_shared = train_params.shared
        self.is_recurrent = train_params.shared_recurrent
        self.masking_type = train_params.masking_type if hasattr(train_params, 'masking_type') else "additive"
        
        self.node_feature_dim = state_size['node_features']
        self.custom_obs_dim = state_size['custom_obs']
        self.agent_id_dim = 1
        
        self.gat_hidden = train_params.gat_hidden_size if hasattr(train_params, 'gat_hidden_size') else 64
        self.gat_heads = train_params.gat_heads if hasattr(train_params, 'gat_heads') else 2

        # GAT Layers
        self.gat1 = GATConv(self.node_feature_dim, self.gat_hidden, heads=self.gat_heads)
        self.gat2 = GATConv(self.gat_hidden * self.gat_heads, self.gat_hidden, heads=1)

        self.extracted_features_dim = self.gat_hidden + self.custom_obs_dim + self.agent_id_dim

        # Network creation
        if self.is_recurrent:
            # The recurrent case with shared linear and lstm cell
            self.fc = nn.Linear(self.extracted_features_dim, train_params.linear_size)
            self.fc_activation = self._get_activation()
            self.lstm = nn.LSTM(train_params.linear_size, train_params.hidden_size)
            self.fc_actor = nn.Linear(train_params.hidden_size, action_size)
            self.fc_critic = nn.Linear(train_params.hidden_size, 1)
        else:
            # The separate network case
            if not train_params.shared:
                critic_layers = self._build_network(False, train_params.critic_mlp_depth, train_params.critic_mlp_width)
                critic_layers["critic_last_layer"] = nn.Linear(train_params.critic_mlp_width, 1)
                self._critic_network = nn.Sequential(critic_layers)

                actor_layers = self._build_network(True, train_params.actor_mlp_depth, train_params.actor_mlp_width)
                actor_layers["actor_last_layer"] = nn.Linear(train_params.actor_mlp_width, self.action_size)
                self._actor_network = nn.Sequential(actor_layers)
            else:
                # The shared case
                base_layers = self._build_network(False, train_params.critic_mlp_depth, train_params.critic_mlp_width)
                self._base_network = nn.Sequential(base_layers)

                self.fc_critic = nn.Linear(train_params.critic_mlp_width, 1)
                self.fc_actor = nn.Linear(train_params.critic_mlp_width, self.action_size)

        # Network orthogonal initialization
        def weights_init(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.orthogonal_(m.weight, nn.init.calculate_gain(self.activation.lower()))
                torch.nn.init.zeros_(m.bias)

        with torch.no_grad():
            if self.is_recurrent:
                # Initialization
                self.fc.apply(weights_init)
                self.fc_actor.apply(weights_init)
                self.fc_critic.apply(weights_init)

                # Last layer's weights rescaling
                self.fc_actor.weight.mul_(train_params.last_critic_layer_scaling)
                self.fc_critic.weight.mul_(train_params.last_actor_layer_scaling)
            else:
                if not train_params.shared:
                    # Initialization
                    self._critic_network.apply(weights_init)
                    self._actor_network.apply(weights_init)

                    # Last layer's weights rescaling
                    list(self._critic_network.children())[-1].weight.mul_(train_params.last_critic_layer_scaling)
                    list(self._actor_network.children())[-1].weight.mul_(train_params.last_actor_layer_scaling)
                else:
                    # Initialization
                    self._base_network.apply(weights_init)
                    self.fc_actor.apply(weights_init)
                    self.fc_critic.apply(weights_init)

                    # Last layer's weights rescaling
                    self.fc_actor.weight.mul_(train_params.last_critic_layer_scaling)
                    self.fc_critic.weight.mul_(train_params.last_actor_layer_scaling)

        # Load from file if available
        loading = False

        if "load_model_path" in train_params and train_params.load_model_path is not None:
            loading = self.load(train_params.load_model_path)
        if self.evaluation_mode and not loading:
            sys.exit()

    def _build_network(self, is_actor, nn_depth, nn_width):
        if nn_depth <= 1:
            raise Exception("Networks' depths must be greater than 1")

        network = OrderedDict()
        nn_type = "actor" if is_actor else "critic"

        # First layer
        network["%s_input" % nn_type] = nn.Linear(self.extracted_features_dim, nn_width)
        network["%s_input_activation(%s)" % (nn_type, self.activation)] = self._get_activation()

        # Add hidden layers
        for layer in range(1, nn_depth - 1):
            layer_name = "%s_layer_%d" % (nn_type, layer)

            network[layer_name] = nn.Linear(nn_width, nn_width)
            network[layer_name + ("_activation(%s)" % self.activation)] = self._get_activation()

        return network
        
    def _extract_features(self, state_data):
        x, edge_index = state_data.x, state_data.edge_index
        batch = state_data.batch if hasattr(state_data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        # GAT feature extraction
        x = self._get_activation()(self.gat1(x, edge_index))
        x = self._get_activation()(self.gat2(x, edge_index))
        
        # Global pooling
        x = global_mean_pool(x, batch)
        
        # Reshape custom obs to match batch size
        num_graphs = x.size(0)
        custom_obs = state_data.custom_obs.view(num_graphs, -1)
        agent_id = state_data.agent_id.view(num_graphs, -1)
        
        return torch.cat([x, custom_obs, agent_id], dim=1)

    def act_forward(self, state_data, action_mask, hidden=None):
        features = self._extract_features(state_data)
        
        if self.is_recurrent:
            assert hidden is not None, "The network is recurrent but no hidden value has been passed, this should not happen!"

            x = self.fc_activation(self.fc(features))
            # during act the sequence will contain only an element
            x = x.view(-1, 1, self.recurrent_linear_size)
            # lstm_hidden is a tuple containing hidden state (short-term memory) and cell state (long-term memory)
            x, lstm_hidden = self.lstm(x, hidden)
            x = self.fc_actor(x)
            x = x.squeeze()
            
            if self.masking_type == "multiplicative":
                # 1. Raw Probabilities (Vector 5 chiều)
                raw_probs = self.softmax(x)
                # 2 & 3. Masking Operation (Nhân vô hướng loại trừ hành động không hợp lệ)
                masked_probs = raw_probs * action_mask.float()
                # 4. Re-normalization (Tái chuẩn hóa tổng xác suất = 1)
                sum_probs = masked_probs.sum(dim=-1, keepdim=True)
                valid_action_probs = masked_probs / (sum_probs + 1e-10)
                return valid_action_probs, lstm_hidden
            else:
                # Additive Pre-Softmax (Tiêu chuẩn)
                x = torch.where(action_mask, x, self.masking_value)
                return self.softmax(x), lstm_hidden

        else:
            if self.is_shared:
                x = self._base_network(features)
                action_logits = self.fc_actor(x)
            else:
                action_logits = self._actor_network(features)

            if self.masking_type == "multiplicative":
                # 1. Raw Probabilities
                raw_probs = self.softmax(action_logits)
                # 2 & 3. Masking Operation
                masked_probs = raw_probs * action_mask.float()
                # 4. Re-normalization
                sum_probs = masked_probs.sum(dim=-1, keepdim=True)
                valid_action_probs = masked_probs / (sum_probs + 1e-10)
                return valid_action_probs, None
            else:
                # Additive Pre-Softmax
                action_logits = torch.where(action_mask, action_logits, self.masking_value)
                return self.softmax(action_logits), None

    def evaluate_forward(self, state_data, action_mask, hidden=None):
        features = self._extract_features(state_data)
        
        if self.is_recurrent:
            x = self.fc_activation(self.fc(features))
            x = x.view(-1, 1, self.recurrent_linear_size)
            x, lstm_hidden = self.lstm(x, hidden)
            # Actor
            action_probs = self.fc_actor(x)
            action_probs = action_probs.squeeze(1) # maintain batch dim
            
            if self.masking_type == "multiplicative":
                # 1. Raw Probabilities
                raw_probs = self.softmax(action_probs)
                # 2 & 3. Masking Operation
                masked_probs = raw_probs * action_mask.float()
                # 4. Re-normalization
                sum_probs = masked_probs.sum(dim=-1, keepdim=True)
                valid_action_probs = masked_probs / (sum_probs + 1e-10)
            else:
                action_probs = torch.where(action_mask, action_probs, self.masking_value)
                valid_action_probs = self.softmax(action_probs)
            
            # Critic
            value = self.fc_critic(x)
            value = value.squeeze(-1) # maintain sequence/batch dim

            return valid_action_probs, value
        else:
            if self.is_shared:
                x = self._base_network(features)
                action_logits = self.fc_actor(x)
                value = self.fc_critic(x)
            else:
                action_logits = self._actor_network(features)
                value = self._critic_network(features)

            if self.masking_type == "multiplicative":
                # 1. Raw Probabilities
                raw_probs = self.softmax(action_logits)
                # 2 & 3. Masking Operation
                masked_probs = raw_probs * action_mask.float()
                # 4. Re-normalization
                sum_probs = masked_probs.sum(dim=-1, keepdim=True)
                valid_action_probs = masked_probs / (sum_probs + 1e-10)
            else:
                action_logits = torch.where(action_mask, action_logits, self.masking_value)
                valid_action_probs = self.softmax(action_logits)

            return valid_action_probs, value

    def _get_activation(self):
        if self.activation == "ReLU":
            return nn.ReLU()
        elif self.activation == "Tanh":
            return nn.Tanh()
        else:
            print(self.activation)
            raise Exception("The specified activation function don't exists or is not available")

    def save(self, path):
        try:
            torch.save(self.state_dict(), path)
        except FileNotFoundError:
            print("\nCould not save the model because the desired path doesn't exist.")

    def load(self, path):
        if os.path.exists(path):
            self.load_state_dict(torch.load(path))
            return True
        else:
            print("Loading file failed. File not found.")
            return False
