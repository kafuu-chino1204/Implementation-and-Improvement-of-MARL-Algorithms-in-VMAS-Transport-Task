#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import torch

from vmas import render_interactively
from vmas.simulator.core import Agent, Box, Landmark, Sphere, World
from vmas.simulator.heuristic_policy import BaseHeuristicPolicy
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color, ScenarioUtils


class Scenario(BaseScenario):
    def make_world(self, batch_dim: int, device: torch.device, **kwargs):
        # 设定智能体数量，默认为4个
        n_agents = kwargs.pop("n_agents", 4)
        # 设定需要运输的包裹数量
        self.n_packages = kwargs.pop("n_packages", 1)
        # 包裹的物理属性：长宽和质量
        self.package_width = kwargs.pop("package_width", 0.15)
        self.package_length = kwargs.pop("package_length", 0.15)
        self.package_mass = kwargs.pop("package_mass", 50) # 质量很大，单个智能体推不动，强制要求合作
        ScenarioUtils.check_kwargs_consumed(kwargs)

        self.shaping_factor = 100 # 奖励缩放因子，用于放大距离奖励
        self.world_semidim = 1
        self.agent_radius = 0.03

        # 初始化物理世界
        world = World(
            batch_dim,
            device,
            x_semidim=self.world_semidim
            + 2 * self.agent_radius
            + max(self.package_length, self.package_width),
            y_semidim=self.world_semidim
            + 2 * self.agent_radius
            + max(self.package_length, self.package_width),
        )
        # 添加智能体 (Agents)
        for i in range(n_agents):
            agent = Agent(
                name=f"agent_{i}",
                shape=Sphere(self.agent_radius),
                u_multiplier=0.6, # 力的倍率，模拟推力
            )
            world.add_agent(agent)
        # 添加地标 (终点 Goal)
        goal = Landmark(
            name="goal",
            collide=False, # 终点是不可以碰撞的（虚拟点）
            shape=Sphere(radius=0.15),
            color=Color.LIGHT_GREEN,
        )
        world.add_landmark(goal)
        
        # 添加包裹 (Package/Box)
        self.packages = []
        for i in range(self.n_packages):
            package = Landmark(
                name=f"package {i}",
                collide=True,   # 包裹必须可以碰撞，这样智能体才能推它
                movable=True,   # 包裹是可移动的
                mass=self.package_mass,
                shape=Box(length=self.package_length, width=self.package_width),
                color=Color.RED,
            )
            package.goal = goal
            self.packages.append(package)
            world.add_landmark(package)

        return world

    def reset_world_at(self, env_index: int = None):
        """
        环境重置函数。当回合结束或开始时调用。
        主要作用：随机生成智能体、包裹和终点的位置。
        """
        # 1. 随机放置智能体
        ScenarioUtils.spawn_entities_randomly(
            self.world.agents,
            self.world,
            env_index,
            min_dist_between_entities=self.agent_radius * 2,
            x_bounds=(-self.world_semidim, self.world_semidim),
            y_bounds=(-self.world_semidim, self.world_semidim),
        )
        
        # 获取智能体位置，防止生成的包裹和终点与智能体重叠
        agent_occupied_positions = torch.stack(
            [agent.state.pos for agent in self.world.agents], dim=1
        )
        if env_index is not None:
            agent_occupied_positions = agent_occupied_positions[env_index].unsqueeze(0)

        goal = self.world.landmarks[0]
        # 2. 随机放置终点和包裹
        ScenarioUtils.spawn_entities_randomly(
            [goal] + self.packages,
            self.world,
            env_index,
            min_dist_between_entities=max(
                package.shape.circumscribed_radius() + goal.shape.radius + 0.01
                for package in self.packages
            ),
            x_bounds=(-self.world_semidim, self.world_semidim),
            y_bounds=(-self.world_semidim, self.world_semidim),
            occupied_positions=agent_occupied_positions,
        )

        # 3. 初始化奖励塑形 (Reward Shaping) 的基准值
        # 这是一个基于势能的奖励（Potential-based Reward）
        # 初始势能 = 包裹到终点的距离 * 因子
        for package in self.packages:
            package.on_goal = self.world.is_overlapping(package, package.goal)

            if env_index is None:
                package.global_shaping = (
                    torch.linalg.vector_norm(
                        package.state.pos - package.goal.state.pos, dim=1
                    )
                    * self.shaping_factor
                )
            else:
                package.global_shaping[env_index] = (
                    torch.linalg.vector_norm(
                        package.state.pos[env_index] - package.goal.state.pos[env_index]
                    )
                    * self.shaping_factor
                )

    # def reward(self, agent: Agent):
    #     """
    #     奖励函数。VMAS会对每个智能体分别调用此函数。
    #     核心逻辑：根据包裹是否靠近终点来给予奖励。
    #     """
    #     is_first = agent == self.world.agents[0]

    #     # 为了提高效率，只在第一个智能体调用时计算全局奖励，后续智能体直接共享
    #     if is_first:
    #         self.rew = torch.zeros(
    #             self.world.batch_dim,
    #             device=self.world.device,
    #             dtype=torch.float32,
    #         )

    #         for package in self.packages:
    #             # 计算当前距离
    #             package.dist_to_goal = torch.linalg.vector_norm(
    #                 package.state.pos - package.goal.state.pos, dim=1
    #             )
    #             package.on_goal = self.world.is_overlapping(package, package.goal)
                
    #             # 视觉效果：到达终点变绿，否则变红
    #             package.color = torch.tensor(
    #                 Color.RED.value,
    #                 device=self.world.device,
    #                 dtype=torch.float32,
    #             ).repeat(self.world.batch_dim, 1)
    #             package.color[package.on_goal] = torch.tensor(
    #                 Color.GREEN.value,
    #                 device=self.world.device,
    #                 dtype=torch.float32,
    #             )

    #             # === 核心奖励公式 ===
    #             # 当前势能 = 当前距离 * 因子
    #             package_shaping = package.dist_to_goal * self.shaping_factor
                
    #             # 奖励 = 上一时刻势能 - 当前时刻势能
    #             # 如果距离缩小，(上时刻 > 当前)，奖励为正
    #             # 如果距离变大，(上时刻 < 当前)，奖励为负
    #             self.rew[~package.on_goal] += (
    #                 package.global_shaping[~package.on_goal]
    #                 - package_shaping[~package.on_goal]
    #             )
    #             # 更新势能用于下一帧计算
    #             package.global_shaping = package_shaping

    #     return self.rew

    def reward(self, agent: Agent):
        is_first = agent == self.world.agents[0]

        # 1. 计算全局奖励（包裹移动奖励）
        if is_first:
            self.rew = torch.zeros(
                self.world.batch_dim,
                device=self.world.device,
                dtype=torch.float32,
            )

            for package in self.packages:
                package.dist_to_goal = torch.linalg.vector_norm(
                    package.state.pos - package.goal.state.pos, dim=1
                )
                package.on_goal = self.world.is_overlapping(package, package.goal)
                
                # 处理颜色逻辑...
                package.color = torch.tensor(Color.RED.value, device=self.world.device, dtype=torch.float32).repeat(self.world.batch_dim, 1)
                package.color[package.on_goal] = torch.tensor(Color.GREEN.value, device=self.world.device, dtype=torch.float32)

                package_shaping = package.dist_to_goal * self.shaping_factor
                self.rew[~package.on_goal] += (
                    package.global_shaping[~package.on_goal]
                    - package_shaping[~package.on_goal]
                )
                package.global_shaping = package_shaping

    
        # 原理：增加一个辅助奖励，鼓励智能体靠近包裹。
        # self.rew 是所有智能体共享的包裹奖励。
        # 我们现在加上一个 agent_reward，是该智能体独有的。
        
        # 计算当前智能体到第一个包裹的距离
        dist_to_package = torch.linalg.vector_norm(
            agent.state.pos - self.packages[0].state.pos, dim=1
        )
        
        # 设置距离惩罚系数 (例如 0.1)。距离越远，扣分越多（或者理解为距离越近，惩罚越小）
        # 这样智能体为了最大化奖励，会试图减小 dist_to_package
        distance_penalty = 0.05 * dist_to_package
        
        # 最终奖励 = 全局包裹奖励 - 个人距离惩罚
        return self.rew - distance_penalty


    def observation(self, agent: Agent):
        """
        观测函数。定义智能体能看到什么信息。
        """
        package_obs = []
        for package in self.packages:
            # 1. 包裹相对于终点的位置 (引导信息)
            package_obs.append(package.state.pos - package.goal.state.pos)
            # 2. 包裹相对于智能体的位置 (关键：让智能体知道去哪里找包裹)
            package_obs.append(package.state.pos - agent.state.pos)
            # 3. 包裹的速度
            package_obs.append(package.state.vel)
            # 4. 包裹是否到达终点
            package_obs.append(package.on_goal.unsqueeze(-1))

        # 拼接所有信息：[自身位置, 自身速度, 包裹信息...]
        return torch.cat(
            [
                agent.state.pos,
                agent.state.vel,
                *package_obs,
            ],
            dim=-1,
        )

    def done(self):
        # 只有当所有包裹都到达终点时，任务结束
        return torch.all(
            torch.stack(
                [package.on_goal for package in self.packages],
                dim=1,
            ),
            dim=-1,
        )


class HeuristicPolicy(BaseHeuristicPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lookahead = 0.0  # evaluate u at this value along the spline
        self.start_vel_dist_from_target_ratio = (
            0.5  # distance away from the target for the start_vel to point
        )
        self.start_vel_behind_ratio = 0.5  # component of start vel pointing directly behind target (other component is normal)
        self.start_vel_mag = 1.0  # magnitude of start_vel (determines speed along the whole trajectory, as spline is recalculated continuously)
        self.hit_vel_mag = 1.0
        self.package_radius = 0.15 / 2
        self.agent_radius = -0.02
        self.dribble_slowdown_dist = 0.0
        self.speed = 0.95

    def compute_action(self, observation: torch.Tensor, u_range: float) -> torch.Tensor:
        self.n_env = observation.shape[0]
        self.device = observation.device
        agent_pos = observation[:, :2]
        # agent_vel = observation[:, 2:4]
        package_pos = observation[:, 6:8] + agent_pos
        goal_pos = -observation[:, 4:6] + package_pos
        # control = self.get_action(goal_pos, curr_pos=agent_pos, curr_vel=agent_vel)
        control = self.dribble(agent_pos, package_pos, goal_pos)
        control *= self.speed * u_range
        return torch.clamp(control, -u_range, u_range)

    def dribble(self, agent_pos, package_pos, goal_pos, agent_vel=None):
        package_disp = goal_pos - package_pos
        ball_dist = package_disp.norm(dim=-1)
        direction = package_disp / ball_dist[:, None]
        hit_pos = package_pos - direction * (self.package_radius + self.agent_radius)
        hit_vel = direction * self.hit_vel_mag
        start_vel = self.get_start_vel(
            hit_pos, hit_vel, agent_pos, self.start_vel_mag * 2
        )
        slowdown_mask = ball_dist <= self.dribble_slowdown_dist
        hit_vel[slowdown_mask, :] *= (
            ball_dist[slowdown_mask, None] / self.dribble_slowdown_dist
        )
        return self.get_action(
            target_pos=hit_pos,
            target_vel=hit_vel,
            curr_pos=agent_pos,
            curr_vel=agent_vel,
            start_vel=start_vel,
        )

    def hermite(self, p0, p1, p0dot, p1dot, u=0.0, deriv=0):
        # Formatting
        u = u.reshape((-1,))

        # Calculation
        U = torch.stack(
            [
                self.nPr(3, deriv) * (u ** max(0, 3 - deriv)),
                self.nPr(2, deriv) * (u ** max(0, 2 - deriv)),
                self.nPr(1, deriv) * (u ** max(0, 1 - deriv)),
                self.nPr(0, deriv) * (u**0),
            ],
            dim=1,
        ).float()
        A = torch.tensor(
            [
                [2.0, -2.0, 1.0, 1.0],
                [-3.0, 3.0, -2.0, -1.0],
                [0.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ],
            device=U.device,
        )
        P = torch.stack([p0, p1, p0dot, p1dot], dim=1)
        ans = U[:, None, :] @ A[None, :, :] @ P
        ans = ans.squeeze(1)
        return ans

    def nPr(self, n, r):
        if r > n:
            return 0
        ans = 1
        for k in range(n, max(1, n - r), -1):
            ans = ans * k
        return ans

    def get_start_vel(self, pos, vel, start_pos, start_vel_mag):
        start_vel_mag = torch.as_tensor(start_vel_mag, device=self.device).view(-1)
        goal_disp = pos - start_pos
        goal_dist = goal_disp.norm(dim=-1)
        vel_mag = vel.norm(dim=-1)
        vel_dir = vel.clone()
        vel_dir[vel_mag > 0] /= vel_mag[vel_mag > 0, None]
        goal_dir = goal_disp / goal_dist[:, None]

        vel_dir_normal = torch.stack([-vel_dir[:, 1], vel_dir[:, 0]], dim=1)
        dot_prod = (goal_dir * vel_dir_normal).sum(dim=1)
        vel_dir_normal[dot_prod > 0, :] *= -1

        dist_behind_target = self.start_vel_dist_from_target_ratio * goal_dist
        point_dir = -vel_dir * self.start_vel_behind_ratio + vel_dir_normal * (
            1 - self.start_vel_behind_ratio
        )

        target_pos = pos + point_dir * dist_behind_target[:, None]
        target_disp = target_pos - start_pos
        target_dist = target_disp.norm(dim=1)
        start_vel_aug_dir = target_disp
        start_vel_aug_dir[target_dist > 0] /= target_dist[target_dist > 0, None]
        start_vel = start_vel_aug_dir * start_vel_mag[:, None]
        return start_vel

    def get_action(
        self,
        target_pos,
        target_vel=None,
        start_pos=None,
        start_vel=None,
        curr_pos=None,
        curr_vel=None,
    ):
        if curr_pos is None:  # If None, target_pos is assumed to be a relative position
            curr_pos = torch.zeros(target_pos.shape, device=self.device)
        if curr_vel is None:  # If None, curr_vel is assumed to be 0
            curr_vel = torch.zeros(target_pos.shape, device=self.device)
        if (
            start_pos is None
        ):  # If None, start_pos is assumed to be the same as curr_pos
            start_pos = curr_pos
        if target_vel is None:  # If None, target_vel is assumed to be 0
            target_vel = torch.zeros(target_pos.shape, device=self.device)
        if start_vel is None:  # If None, start_vel is calculated with get_start_vel
            start_vel = self.get_start_vel(
                target_pos, target_vel, start_pos, self.start_vel_mag * 2
            )

        u_start = torch.ones(curr_pos.shape[0], device=self.device) * self.lookahead
        des_curr_pos = self.hermite(
            start_pos,
            target_pos,
            start_vel,
            target_vel,
            u=u_start,
            deriv=0,
        )
        des_curr_vel = self.hermite(
            start_pos,
            target_pos,
            start_vel,
            target_vel,
            u=u_start,
            deriv=1,
        )
        des_curr_pos = torch.as_tensor(des_curr_pos, device=self.device)
        des_curr_vel = torch.as_tensor(des_curr_vel, device=self.device)
        control = 0.5 * (des_curr_pos - curr_pos) + 0.5 * (des_curr_vel - curr_vel)
        return control


if __name__ == "__main__":
    render_interactively(__file__, control_two_agents=True)
