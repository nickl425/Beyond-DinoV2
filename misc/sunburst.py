import pandas as pd
import plotly.graph_objs as go
import os

def create_taxonomy_sunburst(taxonomy_csv_path, taxonomy_column, color_discrete_sequence=None):
    df = pd.read_csv(taxonomy_csv_path)
    data = []
    taxonomy_data = df[taxonomy_column].dropna()
    
    for entry in taxonomy_data:
        levels = entry.split("/")
        for i in range(1, len(levels) + 1):
            full_path = "/".join(levels[:i])
            data.append({
                "ids": full_path,
                "labels": levels[i-1],
                "parents": "/".join(levels[:i-1]) if i > 1 else "",
                "level": i
            })
    
    hierarchy_df = pd.DataFrame(data)
    path_counts = hierarchy_df['ids'].value_counts().reset_index()
    path_counts.columns = ['ids', 'count']
    merged_df = hierarchy_df.merge(path_counts, on='ids', how='left').drop_duplicates(subset=['ids'])

    if color_discrete_sequence is None:
        color_discrete_sequence = [
            '#f7fbff', '#deebf7', '#c6dbef', '#9ecae1', 
            '#6baed6', '#4292c6', '#2171b5', '#08519c', '#08306b'
        ]
    
    fig = go.Figure(go.Sunburst(
        ids=merged_df['ids'],
        labels=merged_df['labels'],
        parents=merged_df['parents'],
        values=merged_df['count'],
        maxdepth=None,
        marker=dict(
            colors=merged_df['level'],
            colorscale='Blues',
            showscale=True,
            colorbar=dict(
                title='Taxonomy Depth',
                title_side='right'
            )
        ),
        branchvalues='total',
        textinfo='label+value+percent entry',
    ))

    fig.update_layout(
        title_text=os.path.basename(os.path.dirname(taxonomy_csv_path)),
        title_x=0.5,
        width=1000,
        height=1000,
        margin=dict(t=50, l=25, r=25, b=25)
    )

    return fig

# Define input files
datasets = {
    "ZooScanNet": "/fast/project/HFMI_AqQua/masterthesis_nick/labeld/labeld/ZooScanNet/taxa.csv",
}

taxonomy_column = 'lineage_level1'

# Export directory
export_dir = "./sunburst_exports"
os.makedirs(export_dir, exist_ok=True)

# Generate and export figures
for name, path in datasets.items():
    fig = create_taxonomy_sunburst(path, taxonomy_column)
    
    # Try PNG export first
    try:
        export_path = os.path.join(export_dir, f"{name}_sunburst.png")
        fig.write_image(export_path, width=10000, height=10000, scale=1)
        print(f"✓ Exported PNG: {export_path}")
    except Exception as e:
        print(f"✗ PNG export failed: {e}")
        # Fallback to HTML
        export_path_html = os.path.join(export_dir, f"{name}_sunburst.html")
        #fig.write_html(export_path_html)
        fig.write_image("figure.pdf")
        print(f"✓ Exported HTML instead: {export_path_html}")