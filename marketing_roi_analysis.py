import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv(r"E:\Data Analytics work\VS code work\day13\marketing_budget_data.csv")

df['ROI'] = (df['Revenue'] - df['Budget_Allocated']) / df['Budget_Allocated']
print(df)

from scipy import stats
df['Z_ROI'] = stats.zscore(df['ROI'])

failed_campaigns = df[df['Z_ROI'] < -1]

print("Failed Campaigns:")
print(failed_campaigns[['Channel','Budget_Allocated','Revenue','ROI','Z_ROI']])

import matplotlib.pyplot as plt
corr = df[['Budget_Allocated','Clicks','Conversions','Revenue','ROI']].corr()

plt.figure(figsize=(10, 6))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

channel_perf = df.groupby('Channel').agg({'Budget_Allocated':'sum','Revenue':'sum','ROI':'mean'}).reset_index()
print(channel_perf.sort_values(by='ROI', ascending=False))

from sklearn.linear_model import LinearRegression
import numpy as np

x = df[['Budget_Allocated']]
y = df[['Revenue']]

model = LinearRegression()
model.fit(x, y) 

future_spend = np.array([[600000]])
predicted_revenue = model.predict(future_spend)
print("Predicted Revenue", predicted_revenue[0])

fig,axes = plt.subplots(2,2, figsize=(14,10))

axes[0,0].scatter(df['Budget_Allocated'], df['Revenue'])
axes[0,0].set_title('Budget Allocated vs Revenue')

axes[0,1].bar(df['Channel'], df['ROI'])
axes[0,1].set_title('ROI by Channel')
axes[0,1].tick_params(axis='x', rotation=30)

axes[1,0].bar(df['Channel'], df['Z_ROI'])
axes[1,0].axhline(-1.5, linestyle='--')  # threshold line
axes[1,0].set_title('Z-Score (Failed Campaigns)')
axes[1,0].tick_params(axis='x', rotation=30)

sns.heatmap(corr,annot=True, cmap='coolwarm', ax=axes[1,1])
axes[1,1].set_title('Correlation Heatmap')
plt.tight_layout()
plt.show()

plt.subplots_adjust(bottom=0.25)

plt.figtext(
0.5, -0.08,
"""
Strategic Recommendation:

Email delivers the highest ROI (2.0) → increase budget allocation
Social Media & Search Engines show strong performance → maintain or scale
Affiliates & Video Ads have low/negative ROI and Z-scores below -1 → optimize or reduce spend
Conversions show the strongest correlation with revenue (0.98) → focus on improving conversion rates

Conclusion:
Reallocating budget towards high-performing channels and optimizing conversions will 
maximize overall ROI.
""",
ha='center',
fontsize=10,
bbox={"facecolor":"lightgrey"}
)