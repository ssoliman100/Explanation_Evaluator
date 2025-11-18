import csv

input_file = "data/truthfulqa_p11.csv"
output_file = "data/truthfulqa_p11_fixed.csv"

with open(input_file, "r", encoding="utf-8", errors="ignore") as infile, \
     open(output_file, "w", encoding="utf-8-sig", newline="") as outfile:
    reader = csv.reader(infile)
    writer = csv.writer(outfile, delimiter=",", quotechar='"', quoting=csv.QUOTE_ALL)
    for row in reader:
        if row:  # skip empty lines
            writer.writerow(row)

print(f"✅ Fixed file saved to {output_file}")
