import csv

input_path = "data/truthfulqa_transformed_full.csv"
output_path1 = "data/truthfulqa_p1.csv"
output_path2 = "data/truthfulqa_p2.csv"
log_path = "data/divide_log.txt"

# Read all rows
with open(input_path, "r", encoding="utf-8") as infile:
    reader = list(csv.reader(infile))
    header = reader[0]
    rows = reader[1:]

# Split into two halves
mid = len(rows) // 2
rows1 = rows[:mid]
rows2 = rows[mid:]

# Write first half
with open(output_path1, "w", encoding="utf-8", newline="") as f1:
    writer = csv.writer(f1)
    writer.writerow(header)
    writer.writerows(rows1)

# Write second half
with open(output_path2, "w", encoding="utf-8", newline="") as f2:
    writer = csv.writer(f2)
    writer.writerow(header)
    writer.writerows(rows2)

message = f"Split {len(rows)} records into {output_path1} ({len(rows1)}) and {output_path2} ({len(rows2)})"
print(message)
with open(log_path, "w", encoding="utf-8") as logf:
    logf.write(message + "\n")