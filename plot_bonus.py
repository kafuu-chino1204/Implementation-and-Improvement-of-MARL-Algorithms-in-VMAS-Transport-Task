import pandas as pd
import matplotlib.pyplot as plt
import os

scenario = "transport"
algo = "ippo" 
agent_counts = [2, 4, 6] 
is_improved = False

plt.figure(figsize=(10, 6))

for n in agent_counts:
    suffix = "_improved" if is_improved else ""
    filename = f'results/{scenario}_{algo}{suffix}_agents{n}.csv'
    
    if os.path.exists(filename):
        df = pd.read_csv(filename)
        # 使用 rolling mean 平滑曲线，看起来更清晰
        data = df['reward'].rolling(window=100).mean()
        plt.plot(data, label=f'{n} Agents')
    else:
        print(f"Warning: File {filename} not found.")

plt.title(f"Effect of Agent Count on {algo.upper()} ({scenario})")
plt.xlabel("Training Steps")
plt.ylabel("Average Reward")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(f'results/bonus_comparison_{algo}.png')
plt.show()

print("对比图已生成：results/bonus_comparison_" + algo + ".png")