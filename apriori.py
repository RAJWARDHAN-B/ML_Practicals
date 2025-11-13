import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
# Load dataset
dataset = pd.read_csv('Order3.csv')

# Preview data
print(dataset.head())
# Drop missing values (if any)
dataset.dropna(subset=['Transaction', 'Items'], inplace=True)

# Group items by transaction
basket = (dataset.groupby(['Transaction', 'Items'])['Items']
          .count().unstack().reset_index().fillna(0)
          .set_index('Transaction'))

# Convert counts to 0/1 (binary values)
def encode_units(x):
    return 1 if x >= 1 else 0

basket_sets = basket.applymap(encode_units)
# Apply Apriori
frequent_itemsets = apriori(basket_sets, min_support=0.01, use_colnames=True)

# Sort by support
frequent_itemsets = frequent_itemsets.sort_values(by='support', ascending=False)

print(frequent_itemsets.head())
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)
rules = rules.sort_values(by='lift', ascending=False)

print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))
import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))
plt.scatter(rules['support'], rules['confidence'], alpha=0.6, c=rules['lift'], cmap='viridis')
plt.colorbar(label='Lift')
plt.title('Association Rules')
plt.xlabel('Support')
plt.ylabel('Confidence')
plt.show()
for index, rule in rules.head(10).iterrows():
    print(f"Rule: {list(rule['antecedents'])} → {list(rule['consequents'])}")
    print(f"Support: {rule['support']:.3f}, Confidence: {rule['confidence']:.3f}, Lift: {rule['lift']:.3f}\n")




import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import matplotlib.pyplot as plt
# Load dataset without header
dataset = pd.read_csv('Order2.csv', header=None)

# Display first few transactions
print(dataset.head())
# Convert DataFrame into list of lists
# Create an empty list to store all transactions
transactions = []

# Go through each row in the dataset
for i in range(len(dataset)):
    # Create a list to store items from this row
    items = []
    
    # Go through each column (item) in the row
    for j in range(len(dataset.columns)):
        # If the cell is not empty, add the item to the list
        if pd.notna(dataset.iloc[i, j]):
            items.append(dataset.iloc[i, j])
    
    # Add this list of items (one transaction) to the main list
    transactions.append(items)
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df = pd.DataFrame(te_ary, columns=te.columns_)
frequent_itemsets = apriori(df, min_support=0.01, use_colnames=True)
frequent_itemsets = frequent_itemsets.sort_values(by='support', ascending=False)

print(frequent_itemsets.head())
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)
rules = rules.sort_values(by='lift', ascending=False)

print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(10))
plt.figure(figsize=(8,6))
plt.scatter(rules['support'], rules['confidence'], alpha=0.6, c=rules['lift'], cmap='plasma')
plt.colorbar(label='Lift')
plt.title('Association Rules (Apriori)')
plt.xlabel('Support')
plt.ylabel('Confidence')
plt.show()
for index, rule in rules.head(10).iterrows():
    print(f"Rule: {list(rule['antecedents'])} → {list(rule['consequents'])}")
    print(f"Support: {rule['support']:.3f}, Confidence: {rule['confidence']:.3f}, Lift: {rule['lift']:.3f}\n")


from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder
import matplotlib.pyplot as plt
