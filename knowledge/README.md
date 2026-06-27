# Disease Knowledge Table

The file `disease_knowledge_template.csv` is the starting point for KGAR-Net.

Before running final experiments, make sure:

1. `class_name` exactly matches dataset class names or label columns.
2. `crop`, `disease`, and `pathogen_type` are manually checked.
3. Symptom and attribute terms use consistent spelling.
4. `confusable_classes` uses class names separated by semicolons.
5. Unknown entries are left as `unknown`, not invented.

For a dataset-specific experiment, create a copy:

```bash
cp knowledge/disease_knowledge_template.csv knowledge/plantdoc_knowledge.csv
```

Then edit class names and attributes to match the actual dataset.

