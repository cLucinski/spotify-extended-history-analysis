# app.py
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from scipy.stats import gaussian_kde
import io
import gc
import os
import uuid
import zipfile
from datetime import date, timedelta
from zoneinfo import available_timezones
from spotify_api import (
    get_spotify_client,
    batch_search_album_covers,
    display_album_grid,
    display_album_carousel,
    get_albums_for_cover_search,
    create_album_covers_zip,
)
from timezone_utils import (
    localize_streaming_df,
    open_geoip_reader,
    find_geoip_db,
    download_geoip_db,
)
from chart_utils import format_date_range, show_chart

# ============================================================================
# UNZIP FILE FUNCTIONS
# ============================================================================

# Safety limits for zip extraction (in-memory, no disk writes)
MAX_ZIP_TOTAL_UNCOMPRESSED = 2 * 1024**3   # 2 GB across all files in one zip
MAX_ZIP_FILE_UNCOMPRESSED = 500 * 1024**2  # 500 MB for any single file
MAX_ZIP_MEMBER_COUNT = 5000                # guard against tiny-file bombs


class _InMemoryUploadedFile:
    """Minimal stand-in for Streamlit's UploadedFile, backed by in-memory bytes."""
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._data


def _is_streaming_history_json(filename: str) -> bool:
    base = os.path.basename(filename)
    return base.lower().startswith("streaming_history_audio_") and base.lower().endswith(".json")


def extract_audio_files_from_uploads(uploaded_files):
    """
    Accepts a mix of raw .json uploads and Spotify export .zip uploads.
    Zips are read entirely in memory - nothing is ever written to disk,
    so path traversal isn't a concern. Only Streaming_History_Audio_*.json
    entries are pulled out; everything else in the zip is ignored.
    """
    result = []

    for f in uploaded_files:
        name_lower = f.name.lower()

        if name_lower.endswith(".zip"):
            try:
                zf = zipfile.ZipFile(io.BytesIO(f.getvalue()))
            except zipfile.BadZipFile:
                st.sidebar.error(f"'{f.name}' doesn't look like a valid zip file.")
                continue

            infos = zf.infolist()

            if len(infos) > MAX_ZIP_MEMBER_COUNT:
                st.sidebar.error(f"'{f.name}' contains too many files ({len(infos):,}) — skipping.")
                continue

            total_uncompressed = sum(i.file_size for i in infos)
            if total_uncompressed > MAX_ZIP_TOTAL_UNCOMPRESSED:
                st.sidebar.error(
                    f"'{f.name}' would expand to over "
                    f"{MAX_ZIP_TOTAL_UNCOMPRESSED / 1024**3:.1f} GB — skipping as a safety precaution."
                )
                continue

            found_any = False
            for info in infos:
                if info.is_dir() or not _is_streaming_history_json(info.filename):
                    continue
                if info.file_size > MAX_ZIP_FILE_UNCOMPRESSED:
                    st.sidebar.warning(f"Skipping '{info.filename}' — unexpectedly large.")
                    continue
                try:
                    data = zf.read(info)
                except Exception as e:
                    st.sidebar.warning(f"Couldn't read '{info.filename}': {e}")
                    continue
                result.append(_InMemoryUploadedFile(os.path.basename(info.filename), data))
                found_any = True

            if not found_any:
                st.sidebar.warning(
                    f"No 'Streaming_History_Audio_*.json' files found inside '{f.name}'. "
                    "Make sure this is the zip Spotify emailed you."
                )

        elif name_lower.endswith(".json"):
            result.append(f)
        else:
            st.sidebar.warning(f"Skipping unrecognized file: {f.name}")

    return result

# Configure Streamlit
st.set_page_config(page_title="Spotify Extended Streaming History", layout="wide")

# ============================================================================
# CHART FUNCTIONS
# ============================================================================

def create_timeline_chart(aggregates, frequency, analysis_type):
    """Create timeline chart based on selected frequency and analysis type"""
    is_playtime = analysis_type == 'Total Playtime'

    if frequency == 'Daily':
        data = aggregates['daily_listens'].copy()
        data['date_dt'] = pd.to_datetime(data['date'])
        
        if is_playtime:
            y_col = 'total_hours'
            title = 'Daily Listening Time'
            y_label = 'Hours Played'
            y_hoverlabel = 'Hours'
        else:
            y_col = 'count'
            title = 'Daily Number of Plays'
            y_label = 'Number of Plays'
            y_hoverlabel = 'Plays'
        
        fig = px.bar(data, x='date_dt', y=y_col, 
                     title=title,
                     labels={'date_dt': 'Date', y_col: y_label})
        
    else:  # Monthly
        data = aggregates['monthly_listens'].copy()
        
        if is_playtime:
            y_col = 'total_hours'
            title = 'Monthly Listening Time'
            y_label = 'Hours Played'
            y_hoverlabel = 'Hours'
        else:
            y_col = 'count'
            title = 'Monthly Number of Plays'
            y_label = 'Number of Plays'
            y_hoverlabel = 'Plays'
            
        fig = px.bar(data, x='month', y=y_col,
                    title=title,
                    labels={'month': 'Month', y_col: y_label})
    
    fig.update_layout(
        hovermode='x unified',
        showlegend=False,
        height=400
    )
    
    fmt = ".2f" if is_playtime else "d"
    fig.update_traces(hovertemplate=f"Date:  %{{x:.}}<br />{y_hoverlabel}: %{{y:{fmt}}}")
    
    return fig

def create_top_artists_chart(aggregates, top_n, analysis_type):
    """Create horizontal bar chart for top artists with rank-based coloring"""
    if analysis_type == 'Total Playtime':
        top_artists = aggregates['top_artists_time'].head(top_n)
        title = f'Top {top_n} Artists by Playtime'
        x_label = 'Hours Played'
    else:
        top_artists = aggregates['top_artists_count'].head(top_n)
        title = f'Top {top_n} Artists by Plays'
        x_label = 'Number of Plays'
    
    # Convert Series to DataFrame for ranking
    chart_df = pd.DataFrame({
        'artist': top_artists.index,
        'value': top_artists.values
    })
    
    # Create ranking column with "min" method to handle ties
    chart_df['rank'] = chart_df['value'].rank(method="min", ascending=False).astype(int)
    
    fig = px.bar(
        chart_df,
        x='value', 
        y='artist',
        orientation='h',
        title=title,
        labels={'value': x_label, 'artist': 'Artist'},
        color='rank',
        color_continuous_scale='plasma_r',
    )
    
    fig.update_layout(
        yaxis={'categoryorder': 'total ascending'},
        showlegend=False,
        coloraxis_showscale=False,
        height=1000 if top_n > 30 else 600,
        # Add grid lines for better readability
        xaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='lightgray'
        )
    )

    fig.update_traces(
        hovertemplate=(
            "Artist: %{y}<br>"
            + x_label + ": %{x}<br>"
            + "Rank: %{marker.color}<extra></extra>"
        )
    )
    
    return fig

MAX_LABEL_CHARS = 50

def truncate_label(text, max_chars=MAX_LABEL_CHARS):
    """Shorten a song/album title for chart labels (result is at most max_chars long,
    including the trailing ellipsis). Full titles stay in the data and hover text."""
    text = str(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars - 1].rstrip() + "…"


def create_top_songs_chart(aggregates, top_n, analysis_type):
    """Create horizontal bar chart for top songs with rank-based coloring"""
    if analysis_type == 'Total Playtime':
        top_songs = aggregates['top_songs_time'].head(top_n).copy()
        x_col = 'total_hours'
        title = f'Top {top_n} Songs by Playtime'
        x_label = 'Hours Played'
    else:
        top_songs = aggregates['top_songs_count'].head(top_n).copy()
        x_col = 'count'
        title = f'Top {top_n} Songs by Plays'
        x_label = 'Number of Plays'
    
    # # Truncate song titles
    # top_songs['short_track_name'] = top_songs['master_metadata_track_name'].apply(lambda x: x[:25] + '...' if len(x) > 25 else x[:25])

    top_songs['song_and_artist'] = top_songs['master_metadata_track_name'] + ' - ' + top_songs['master_metadata_album_artist_name']
    # Axis label: title truncated to 50 chars, artist kept intact
    top_songs['short_label'] = (
        top_songs['master_metadata_track_name'].apply(truncate_label)
        + ' - ' + top_songs['master_metadata_album_artist_name']
    )
    
    # Create ranking column with "min" method to handle ties
    top_songs['rank'] = top_songs[x_col].rank(method="min", ascending=False).astype(int)
    
    fig = px.bar(
        top_songs, 
        x=x_col, 
        y='song_and_artist',
        orientation='h',
        title=title,
        labels={x_col: x_label, 'song_and_artist': 'Song'},
        color='rank',
        color_continuous_scale='plasma_r',
        custom_data=['song_and_artist']
    )
    
    fig.update_layout(
        yaxis={'categoryorder': 'total ascending'},
        showlegend=False,
        coloraxis_showscale=False,
        height=1000 if top_n > 30 else 600,
        # Add grid lines for better readability
        xaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='lightgray'
        )
    )
    
    # Show shortened labels on the axis. The bars stay keyed by the full
    # "song - artist" text, so hover shows the full title and two titles that
    # truncate identically can't merge into one bar.
    fig.update_yaxes(
        tickmode='array',
        tickvals=top_songs['song_and_artist'].tolist(),
        ticktext=top_songs['short_label'].tolist(),
    )
    # Plotly's default hover reuses the axis tick text (the shortened label), so
    # build the tooltip from the full title instead.
    fig.update_traces(
        hovertemplate=(
            "Song: %{customdata[0]}<br>"
            + x_label + ": %{x}<br>"
            + "Rank: %{marker.color}<extra></extra>"
        )
    )
    
    # Customize color scale
    # fig.update_coloraxes(
    #     # colorbar_title="Rank",
    #     # colorscale="plasma_r",
    #     showscale=False
    # )
    
    return fig


def create_top_albums_chart(aggregates, top_n, analysis_type):
    """Create horizontal bar chart for top albums with rank-based coloring"""
    if analysis_type == 'Total Playtime':
        top_albums = aggregates['top_albums_time'].head(top_n)
        title = f'Top {top_n} Albums by Playtime'
        x_label = 'Hours Played'
    else:
        top_albums = aggregates['top_albums_count'].head(top_n)
        title = f'Top {top_n} Albums by Plays'
        x_label = 'Number of Plays'
    
    # Convert Series to DataFrame for ranking
    chart_df = pd.DataFrame({
        'album': top_albums.index,
        'value': top_albums.values
    })
    
    # Create ranking column with "min" method to handle ties
    chart_df['rank'] = chart_df['value'].rank(method="min", ascending=False).astype(int)
    
    fig = px.bar(
        chart_df,
        x='value', 
        y='album',
        orientation='h',
        title=title,
        labels={'value': x_label, 'album': 'Album'},
        color='rank',
        color_continuous_scale='plasma_r',
        custom_data=['album'],
    )
    
    fig.update_layout(
        yaxis={'categoryorder': 'total ascending'},
        showlegend=False,
        coloraxis_showscale=False,
        height=1000 if top_n > 30 else 600,
        # Add grid lines for better readability
        xaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='lightgray'
        )
    )
    
    # Shortened axis labels; bars stay keyed by the full album name (see songs chart)
    fig.update_yaxes(
        tickmode='array',
        tickvals=chart_df['album'].tolist(),
        ticktext=[truncate_label(a) for a in chart_df['album']],
    )
    # Hover from the full album name, not the shortened tick text
    fig.update_traces(
        hovertemplate=(
            "Album: {customdata[0]}<br>"
            + x_label + ": %{x}<br>"
            + "Rank: %{marker.color}<extra></extra>"
        )
    )
    
    return fig

def create_top_podcasts_chart(top_shows: pd.Series, top_n: int = 20):
    if top_shows.empty:
        return None

    df = (
        top_shows
        .head(top_n)
        .reset_index()
        .rename(columns={
            'episode_show_name': 'Podcast',
            0: 'hours_played'
        })
    )

    df['rank'] = df['hours_played'].rank(method='min', ascending=False).astype(int)

    fig = px.bar(
        df,
        x='hours_played',
        y='Podcast',
        color='rank',
        color_continuous_scale='plasma_r',
        orientation='h',
        title=f"Top {min(top_n, len(top_shows))} Podcasts by Listening Time",
        labels={
            'hours_played': 'Hours Played'
        }
    )

    fig.update_layout(
        yaxis={'categoryorder': 'total ascending'},
        showlegend=False,
        coloraxis_showscale=False,
        height=1000 if top_n > 30 else 600,
        # Add grid lines for better readability
        xaxis=dict(
            showgrid=True,
            gridwidth=1,
            gridcolor='lightgray'
        )
    )

    # Remove colour scale
    # fig.update_coloraxes(showscale=False)

    return fig

WEEKDAY_NAMES = ['Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday']
HOUR_LABELS = [f"{(h % 12) or 12} {'AM' if h < 12 else 'PM'}" for h in range(24)]


def create_weekday_hour_heatmap(matrix, title='Hours played by day and hour', week_start='Sunday'):
    """Heatmap of hours played: rows = Sunday..Saturday, columns = hour of day.

    `matrix` is a 7x24 array of hours played (row 0 = Sunday, col 0 = midnight).
    `week_start` is 'Sunday' (Sunday..Saturday) or 'Monday' (Monday..Sunday).
    """
    order = list(range(7)) if week_start == 'Sunday' else [1, 2, 3, 4, 5, 6, 0]
    matrix = np.asarray(matrix)[order]
    day_names = [WEEKDAY_NAMES[i] for i in order]

    fig = px.imshow(
        matrix,
        x=HOUR_LABELS,
        y=day_names,
        color_continuous_scale='plasma',
        aspect='auto',
        labels={'x': 'Hour of day', 'y': 'Day of week', 'color': 'Hours played'},
    )
    fig.update_xaxes(side='top', tickangle=-45)
    fig.update_traces(
        hovertemplate='%{y}, %{x}<br>%{z:.2f} hours played<extra></extra>',
        xgap=2, ygap=2,
    )
    fig.update_layout(
        height=450,
        margin=dict(t=130),
        title=dict(text=title, x=0, xanchor='left', y=0.97, yanchor='top'),
        coloraxis_colorbar=dict(title='Hours'),
    )
    return fig


# Light source shared by the 3D charts. Position is in Plotly scene coordinates
# (range +/-100000): up high, slightly off to one side. Ambient is overall brightness.
LIGHT_3D_POSITION = dict(x=40000, y=-40000, z=100000)
LIGHT_3D_AMBIENT = 0.7


def create_3d_weekday_hour_heatmap(matrix, title='3D Hours played by day and hour', week_start='Sunday'):
    """3D surface plot of hours played: x = hour of day, y = day of week, z = hours.

    `matrix` is a 7x24 array of hours played (row 0 = Sunday, col 0 = midnight).
    `week_start` is 'Sunday' (Sunday..Saturday) or 'Monday' (Monday..Sunday).
    """
    order = list(range(7)) if week_start == 'Sunday' else [1, 2, 3, 4, 5, 6, 0]
    matrix = np.asarray(matrix, dtype=float)[order]
    day_names = [WEEKDAY_NAMES[i] for i in order]

    fig = go.Figure(data=[
        go.Surface(
            z=matrix,
            x=HOUR_LABELS,
            y=day_names,
            colorscale='plasma',
            colorbar=dict(title='Hours'),
            lighting=dict(ambient=LIGHT_3D_AMBIENT),
            lightposition=dict(LIGHT_3D_POSITION),
            hovertemplate=(
                '%{y}, %{x}<br>'
                '%{z:.2f} hours played<extra></extra>'
            ),
        )
    ])

    fig.update_layout(
        title=dict(text=title, x=0, xanchor='left'),
        height=650,
        margin=dict(t=0, l=0, r=0, b=0),
        scene=dict(
            xaxis=dict(title='Hour of day', tickangle=-45),
            yaxis=dict(title='Day of week', autorange='reversed'),
            zaxis=dict(title='Hours played'),
            camera=dict(
                eye=dict(x=1.2, y=-1.6, z=1.0),  # angled view so peaks are visible
                center=dict(x=0, y=0, z=-0.25)
            ),
        ),
    )
    return fig


# The 12 triangles of a box, as indices into its 8 corners:
#   0-3 = bottom corners, 4-7 = the same corners at the top
#   (x0,y0) (x1,y0) (x1,y1) (x0,y1). Every triangle is wound so it faces OUTWARD,
#   which is what makes lighting/shading consistent across all six sides.
_BAR_FACES = np.array([
    (0, 2, 1), (0, 3, 2),   # bottom
    (4, 5, 6), (4, 6, 7),   # top
    (0, 1, 5), (0, 5, 4),   # front  (low y)
    (3, 7, 6), (3, 6, 2),   # back   (high y)
    (0, 4, 7), (0, 7, 3),   # left   (low x)
    (1, 2, 6), (1, 6, 5),   # right  (high x)
])


def create_3d_bar_weekday_hour_heatmap(matrix, title='3D Hours played by day and hour',
                                       week_start='Sunday', bar_width=0.8):
    """3D bar chart of hours played: x = hour of day, y = day of week, height = hours.

    Plotly has no native 3D bar trace, so all bars are drawn as boxes inside one
    Mesh3d trace (8 corners + 12 triangles per bar). Bar height and colour both
    show hours played. Slots with no listening are left empty.

    `matrix` is a 7x24 array of hours played (row 0 = Sunday, col 0 = midnight).
    `week_start` is 'Sunday' (Sunday..Saturday) or 'Monday' (Monday..Sunday).
    """
    order = list(range(7)) if week_start == 'Sunday' else [1, 2, 3, 4, 5, 6, 0]
    matrix = np.asarray(matrix, dtype=float)[order]
    day_names = [WEEKDAY_NAMES[i] for i in order]

    day_idx, hour_idx = np.nonzero(matrix > 0)       # only draw slots that have listening
    heights = matrix[day_idx, hour_idx]
    n = len(heights)
    half = bar_width / 2

    x0, x1 = hour_idx - half, hour_idx + half
    y0, y1 = day_idx - half, day_idx + half
    zero = np.zeros(n)
    # corners of every bar, shape (n, 8), in the order _BAR_FACES expects
    xs = np.stack([x0, x1, x1, x0, x0, x1, x1, x0], axis=1)
    ys = np.stack([y0, y0, y1, y1, y0, y0, y1, y1], axis=1)
    zs = np.stack([zero, zero, zero, zero, heights, heights, heights, heights], axis=1)

    # triangle corner indices, shifted by 8 per bar
    tri = (_BAR_FACES[None, :, :] + (np.arange(n) * 8)[:, None, None]).reshape(-1, 3)

    hover = [f"{day_names[d]}, {HOUR_LABELS[h]}<br>{v:.2f} hours played"
             for d, h, v in zip(day_idx, hour_idx, heights)]

    fig = go.Figure(data=[
        go.Mesh3d(
            x=xs.ravel(), y=ys.ravel(), z=zs.ravel(),
            i=tri[:, 0], j=tri[:, 1], k=tri[:, 2],
            intensity=np.repeat(heights, 8),          # one colour per bar
            intensitymode='vertex',
            colorscale='plasma',
            cmin=0,
            cmax=float(matrix.max()) if matrix.size else 1.0,
            colorbar=dict(title='Hours'),
            flatshading=True,
            lighting=dict(ambient=LIGHT_3D_AMBIENT, diffuse=0.8, specular=0.05, roughness=0.9),
            lightposition=dict(LIGHT_3D_POSITION),
            text=np.repeat(hover, 8),
            hovertemplate='%{text}<extra></extra>',
        )
    ])

    fig.update_layout(
        title=dict(text=title, x=0, xanchor='left'),
        height=650,
        margin=dict(t=0, l=0, r=0, b=0),
        scene=dict(
            xaxis=dict(title='Hour of day', tickmode='array',
                       tickvals=list(range(24)), ticktext=HOUR_LABELS, tickangle=-45),
            yaxis=dict(title='Day of week', tickmode='array',
                       tickvals=list(range(7)), ticktext=day_names, autorange='reversed'),
            zaxis=dict(title='Hours played', rangemode='tozero'),
            aspectmode='manual',
            aspectratio=dict(x=2.4, y=1.1, z=0.9),
            camera=dict(
                # Same viewing direction as the surface plot, but 30% further away
                # because this scene is wider and was getting cropped.
                eye=dict(x=1.56, y=-2.08, z=1.3),
                center=dict(x=0, y=0, z=-0.25),
            ),
        ),
    )
    return fig


def _find_extreme(totals, names, pick_max):
    """Return (label, hours_text) for the highest or lowest value in `totals`.

    If several entries tie (very common for the lowest value when some hours are
    never listened to), the label says how many tied instead of arbitrarily
    naming the first one.
    """
    totals = np.asarray(totals, dtype=float)
    target = totals.max() if pick_max else totals.min()
    tied = np.flatnonzero(np.isclose(totals, target))
    if len(tied) == 1:
        return names[tied[0]], f"{target:.2f} hours"
    return f"{len(tied)} tied", f"{target:.2f} hours each"


def find_busiest(totals, names):
    """(label, hours_text) for the entry with the most listening."""
    return _find_extreme(totals, names, pick_max=True)


def find_quietest(totals, names):
    """(label, hours_text) for the entry with the least listening."""
    return _find_extreme(totals, names, pick_max=False)


def show_highlight_metrics(heat):
    """Two rows of three st.metric cards: busiest, then quietest, slot / day / hour.

    `heat` is a 7x24 matrix of hours played (row 0 = Sunday, col 0 = midnight).
    The hours go in parentheses in each metric's label, e.g.
    "Busiest Slot (57.6 hours)", so the big value stays short enough to fit.
    """
    # Row-major order matches heat.ravel() (day-major, then hour)
    slot_names = [f"{d}, {h}" for d in WEEKDAY_NAMES for h in HOUR_LABELS]
    datasets = [
        ("Slot", heat.ravel(), slot_names),
        ("Day", heat.sum(axis=1), WEEKDAY_NAMES),
        ("Hour", heat.sum(axis=0), HOUR_LABELS),
    ]

    for row_name, finder in (("Busiest", find_busiest), ("Quietest", find_quietest)):
        for col, (kind, totals, names) in zip(st.columns(3), datasets):
            value, hours = finder(totals, names)
            col.metric(f"{row_name} {kind} ({hours})", value)


def _add_average_line(fig, avg_value, label):
    """Add a dashed horizontal reference line at `avg_value` with a label."""
    fig.add_hline(
        y=avg_value,
        line_dash='dash',
        line_color='green',
        line_width=2,
        annotation_text=f"{label}: {avg_value:.2f} h",
        annotation_position='top left',
        annotation_font=dict(color='green', size=15),
    )
    return fig


def create_hour_of_day_chart(heat, title='Total hours played by hour of day', show_avg=True):
    """Bar chart of hours played summed across all weekdays for each hour."""
    totals = np.asarray(heat, dtype=float).sum(axis=0)  # sum over days -> 24 values

    df = pd.DataFrame({
        'hour_label': HOUR_LABELS,
        'hours': totals,
    })

    fig = px.bar(
        df,
        x='hour_label',
        y='hours',
        title=title,
        labels={'hour_label': 'Hour of day', 'hours': 'Hours played'},
    )
    fig.update_xaxes(tickangle=-45)
    fig.update_traces(
        hovertemplate='%{x}<br>%{y:.2f} hours played<extra></extra>',
    )
    fig.update_layout(
        height=400,
        showlegend=False,
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridwidth=1, gridcolor='lightgray'),
        margin=dict(t=90),  # room for the annotation
    )

    if show_avg:
        # Average across the 24 hour slots (per hour-of-day slot)
        avg = totals.mean()
        _add_average_line(fig, avg, 'Avg per hour slot')
        
    return fig


def create_day_of_week_chart(heat, title='Total hours played by day of week',
                             week_start='Sunday', show_avg=True):
    """Bar chart of hours played summed across all hours for each weekday."""
    order = list(range(7)) if week_start == 'Sunday' else [1, 2, 3, 4, 5, 6, 0]
    matrix = np.asarray(heat, dtype=float)[order]
    totals = matrix.sum(axis=1)  # sum over hours -> 7 values
    day_names = [WEEKDAY_NAMES[i] for i in order]

    df = pd.DataFrame({
        'day': day_names,
        'hours': totals,
    })

    fig = px.bar(
        df,
        x='day',
        y='hours',
        title=title,
        labels={'day': 'Day of week', 'hours': 'Hours played'},
    )
    fig.update_traces(
        hovertemplate='%{x}<br>%{y:.2f} hours played<extra></extra>',
    )
    fig.update_layout(
        height=400,
        showlegend=False,
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridwidth=1, gridcolor='lightgray'),
        margin=dict(t=90),
    )

    if show_avg:
        # Average across the 7 day slots (per day-of-week slot)
        avg = totals.mean()
        _add_average_line(fig, avg, 'Avg per day')
        
    return fig


def _hour_bucket_pairs(df):
    """Expand each play into (hour_of_day, hours_played) for every hour it covers.

    Same splitting logic as compute_weekday_hour_playtime: a play that straddles
    an hour boundary contributes the fraction of an hour it actually spent in
    each hour. Returns two arrays ready for a weighted KDE.
    """
    if df is None or df.empty:
        return np.array([]), np.array([])

    end = df['ts'].reset_index(drop=True)
    ms = df['ms_played'].to_numpy(dtype='int64')
    start = end - pd.to_timedelta(ms, unit='ms')

    start_floor = start.dt.floor('h')
    end_floor = end.dt.floor('h')
    n_buckets = ((end_floor - start_floor) // pd.Timedelta(hours=1)).to_numpy() + 1

    rep = np.repeat(np.arange(len(end)), n_buckets)
    offset = np.arange(n_buckets.sum()) - np.repeat(np.cumsum(n_buckets) - n_buckets, n_buckets)
    bucket_start = start_floor.to_numpy()[rep] + offset.astype('timedelta64[h]')
    bucket_end = bucket_start + np.timedelta64(1, 'h')

    overlap_start = np.maximum(bucket_start, start.to_numpy()[rep])
    overlap_end = np.minimum(bucket_end, end.to_numpy()[rep])
    hours = (overlap_end - overlap_start) / np.timedelta64(1, 'h')

    hour_of_day = pd.DatetimeIndex(bucket_start).hour.to_numpy()
    return hour_of_day, hours


def create_hour_kde_chart(df, title='Distribution of Listening Across Hours of Day',
                          bw_adjust=1.0, fill=True):
    """KDE of hours played by hour of day, weighted by time spent in each hour.

    The 24-hour clock is treated as a circle: the curve is fitted to the real
    data once (so the smoothing reflects your listening) and then summed 
    over -24h/+24h shifts, so it is smooth across midnight and its area is 
    exactly 1. 
    Each hour's listening is placed at the middle of that hour. 
    `bw_adjust` scales the automatic (Scott) smoothing: below 1 shows more detail, above 1 is smoother.
    """
    hours_arr, weights = _hour_bucket_pairs(df)

    fig = go.Figure()

    if len(hours_arr) == 0 or weights.sum() <= 0:
        fig.update_layout(
            title=title, height=400,
            xaxis=dict(title='Hour of day', tickvals=list(range(0, 24, 2)),
                       ticktext=[HOUR_LABELS[h] for h in range(0, 24, 2)]),
            yaxis=dict(title='Probability per hour'),
        )
        return fig

    xs = np.linspace(0, 24, 400)
    shifts = (-48, -24, 0, 24, 48)  # wrap the circle: sum the curve over whole days
    min_bw = 0.1                    # hours; narrower than the plot grid would give a spike

    def _area(d):
        return np.trapezoid(d, xs) if hasattr(np, "trapezoid") else np.trapz(d, xs)

    # hours_arr holds the START of each hour bucket; use the bucket's middle.
    centres = hours_arr.astype(float) + 0.5

    density = None
    try:
        # Bandwidth comes from the real data (not from shifted copies of it).
        kde = gaussian_kde(centres, weights=weights, bw_method='scott')
        base_bw = float(np.sqrt(kde.covariance[0, 0]))   # automatic smoothing, in hours
        if np.isfinite(base_bw) and base_bw >= min_bw:
            kde.set_bandwidth(kde.factor * max(base_bw * bw_adjust, min_bw) / base_bw)
            density = sum(kde(xs + s) for s in shifts)
            if not (np.isfinite(_area(density)) and _area(density) > 0):
                density = None
    except Exception:
        density = None

    if density is None:
        # Degenerate case: (almost) all listening in a single hour, so there is
        # nothing to smooth -> a narrow wrapped bump around the listening instead.
        centre = float(np.average(centres, weights=weights))
        sd = 0.5 * bw_adjust
        density = sum(
            np.exp(-0.5 * ((xs + s - centre) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
            for s in shifts
        )

    # Normalise so the area under the curve over the 24h day is exactly 1.
    y = density / _area(density)

    fig.add_trace(go.Scatter(
        x=xs, y=y, mode='lines',
        line=dict(color='#2e7d32', width=2.5),
        fill='tozeroy' if fill else None,
        fillcolor='rgba(46, 125, 50, 0.25)' if fill else None,
        name='Probability density',
        hovertemplate='%{x:.1f}h<br>%{y:.4f} per hour<extra></extra>',
    ))

    # Tick labels every 2 hours, using the same AM/PM labels as the heatmap
    tick_hours = list(range(0, 24, 2))
    fig.update_xaxes(
        tickvals=tick_hours,
        ticktext=[HOUR_LABELS[h] for h in tick_hours],
        title='Hour of day',
        range=[0, 24],
    )
    fig.update_yaxes(title='Probability per hour')
    fig.update_layout(
        height=400,
        showlegend=False,
        title=title,
        margin=dict(t=90),
        hovermode='x unified',
    )
    return fig


# TODO: Fix hover labels
# TODO: Improve hover info
# TODO: Create an individual song/artist/album analysis page

def create_cumulative_timeline_chart(aggregates, frequency, analysis_type):
    """Create cumulative timeline chart based on selected frequency and analysis type"""
    if frequency == 'Daily':
        data = aggregates['daily_listens'].copy()
        data['date_dt'] = pd.to_datetime(data['date'])
        
        if analysis_type == 'Total Playtime':
            y_col = 'total_hours'
            title = 'Cumulative Playtime'
            y_label = 'Cumulative Hours Played'
        else:
            y_col = 'count'
            title = 'Cumulative Plays'
            y_label = 'Cumulative Number of Plays'
        
        # Calculate cumulative sum
        data['cumulative'] = data[y_col].cumsum()
        
        fig = px.line(data, x='date_dt', y='cumulative', 
                     title=title,
                     labels={'date_dt': 'Date', 'cumulative': y_label})
        
    else:  # Monthly
        data = aggregates['monthly_listens'].copy()
        
        if analysis_type == 'Total Playtime':
            y_col = 'total_hours'
            title = 'Cumulative Monthly Listening Time'
            y_label = 'Cumulative Hours Played'
        else:
            y_col = 'count'
            title = 'Cumulative Monthly Listening Activity'
            y_label = 'Cumulative Number of Plays'
            
        # Calculate cumulative sum
        data['cumulative'] = data[y_col].cumsum()
        
        fig = px.line(data, x='month', y='cumulative',
                    title=title,
                    labels={'month': 'Month', 'cumulative': y_label})
    
    fig.update_layout(
        hovermode='x unified',
        showlegend=False,
        height=600
    )
    return fig

def create_cumulative_artist_chart(df, top_artists, top_n, frequency, analysis_type):
    """Create cumulative timeline for top artists, ordered by total"""
    top_artist_names = top_artists.head(top_n).index
    
    # Get the filtered data for top artists
    artist_df = df[df['master_metadata_album_artist_name'].isin(top_artist_names)].copy()
    
    if frequency == 'Daily':
        if analysis_type == 'Total Playtime':
            # Group by date and artist, sum playtime
            daily_data = artist_df.groupby(['date_dt', 'master_metadata_album_artist_name'])['hours_played'].sum().reset_index()
        else:
            # Group by date and artist, count plays
            daily_data = artist_df.groupby(['date_dt', 'master_metadata_album_artist_name']).size().reset_index(name='count')
        
        # Create cumulative sum for each artist
        cumulative_data = []
        for artist in top_artist_names:
            artist_data = daily_data[daily_data['master_metadata_album_artist_name'] == artist].sort_values('date_dt')
            if analysis_type == 'Total Playtime':
                artist_data['cumulative'] = artist_data['hours_played'].cumsum()
            else:
                artist_data['cumulative'] = artist_data['count'].cumsum()
            cumulative_data.append(artist_data)
        
        cumulative_df = pd.concat(cumulative_data, ignore_index=True)
        x_col = 'date_dt'
        
    else:  # Monthly
        if analysis_type == 'Total Playtime':
            # Group by month and artist, sum playtime
            monthly_data = artist_df.groupby(['month', 'master_metadata_album_artist_name'])['hours_played'].sum().reset_index()
        else:
            # Group by month and artist, count plays
            monthly_data = artist_df.groupby(['month', 'master_metadata_album_artist_name']).size().reset_index(name='count')
        
        monthly_data['month'] = monthly_data['month'].astype(str)
        
        # Create cumulative sum for each artist
        cumulative_data = []
        for artist in top_artist_names:
            artist_data = monthly_data[monthly_data['master_metadata_album_artist_name'] == artist].sort_values('month')
            if analysis_type == 'Total Playtime':
                artist_data['cumulative'] = artist_data['hours_played'].cumsum()
            else:
                artist_data['cumulative'] = artist_data['count'].cumsum()
            cumulative_data.append(artist_data)
        
        cumulative_df = pd.concat(cumulative_data, ignore_index=True)
        x_col = 'month'
    
    # Calculate final totals for legend ordering
    if analysis_type == 'Total Playtime':
        final_totals = cumulative_df.groupby('master_metadata_album_artist_name')['cumulative'].max().sort_values(ascending=False)
    else:
        # For play count, we need to get the actual total counts from the original data
        if analysis_type == 'Total Playtime':
            final_totals = artist_df.groupby('master_metadata_album_artist_name')['hours_played'].sum().sort_values(ascending=False)
        else:
            final_totals = artist_df['master_metadata_album_artist_name'].value_counts()
    
    # Create ordered category for legend
    legend_order = final_totals.index.tolist()
    
    fig = px.line(
        cumulative_df, 
        x=x_col, 
        y='cumulative',
        color='master_metadata_album_artist_name',
        title=f'Cumulative Listening for Top {top_n} Artists',
        labels={'date_dt': "Date", 
                'cumulative': 'Cumulative Hours Played' if analysis_type == 'Total Playtime' else 'Cumulative Number of Plays',
                'master_metadata_album_artist_name': 'Artist'},
        category_orders={"master_metadata_album_artist_name": legend_order}
    )
    
    fig.update_layout(
        height=1200 if top_n > 30 else 600, 
        showlegend=True,
        legend=dict(
            traceorder='normal'  # This ensures the order is respected
        )
    )
    return fig

def create_cumulative_song_chart(df, top_songs_data, top_n, frequency, analysis_type):
    """Create cumulative timeline for top songs, ordered by total"""
    # Get top songs and create combined identifier
    top_songs = top_songs_data.head(top_n).copy()
    top_songs['song_and_artist'] = top_songs['master_metadata_track_name'] + ' - ' + top_songs['master_metadata_album_artist_name']
    top_song_identifiers = top_songs['song_and_artist'].tolist()
    
    # Create the same identifier in the main dataframe
    df['song_and_artist'] = df['master_metadata_track_name'] + ' - ' + df['master_metadata_album_artist_name']
    song_df = df[df['song_and_artist'].isin(top_song_identifiers)].copy()
    
    if frequency == 'Daily':
        if analysis_type == 'Total Playtime':
            daily_data = song_df.groupby(['date_dt', 'song_and_artist'])['hours_played'].sum().reset_index()
        else:
            daily_data = song_df.groupby(['date_dt', 'song_and_artist']).size().reset_index(name='count')
        
        # Create cumulative sum for each song
        cumulative_data = []
        for song in top_song_identifiers:
            song_data = daily_data[daily_data['song_and_artist'] == song].sort_values('date_dt')
            if analysis_type == 'Total Playtime':
                song_data['cumulative'] = song_data['hours_played'].cumsum()
            else:
                song_data['cumulative'] = song_data['count'].cumsum()
            cumulative_data.append(song_data)
        
        cumulative_df = pd.concat(cumulative_data, ignore_index=True)
        x_col = 'date_dt'
        
    else:  # Monthly
        if analysis_type == 'Total Playtime':
            monthly_data = song_df.groupby(['month', 'song_and_artist'])['hours_played'].sum().reset_index()
        else:
            monthly_data = song_df.groupby(['month', 'song_and_artist']).size().reset_index(name='count')
        
        monthly_data['month'] = monthly_data['month'].astype(str)
        
        # Create cumulative sum for each song
        cumulative_data = []
        for song in top_song_identifiers:
            song_data = monthly_data[monthly_data['song_and_artist'] == song].sort_values('month')
            if analysis_type == 'Total Playtime':
                song_data['cumulative'] = song_data['hours_played'].cumsum()
            else:
                song_data['cumulative'] = song_data['count'].cumsum()
            cumulative_data.append(song_data)
        
        cumulative_df = pd.concat(cumulative_data, ignore_index=True)
        x_col = 'month'
    
    # Calculate final totals for legend ordering
    if analysis_type == 'Total Playtime':
        final_totals = cumulative_df.groupby('song_and_artist')['cumulative'].max().sort_values(ascending=False)
    else:
        final_totals = song_df['song_and_artist'].value_counts()
    
    legend_order = final_totals.index.tolist()
    
    fig = px.line(
        cumulative_df, 
        x=x_col, 
        y='cumulative',
        color='song_and_artist',
        title=f'Cumulative Listening for Top {top_n} Songs',
        labels={'date_dt': "Date", 
                'cumulative': 'Cumulative Hours Played' if analysis_type == 'Total Playtime' else 'Cumulative Number of Plays',
                'song_and_artist': 'Song - Artist'},
        category_orders={"song_and_artist": legend_order}
    )
    
    # Shorten legend entries (title truncated to 50 chars, artist kept). Only the
    # legend name changes; hover text still shows the full title.
    short_names = dict(zip(
        top_songs['song_and_artist'],
        top_songs['master_metadata_track_name'].apply(truncate_label)
        + ' - ' + top_songs['master_metadata_album_artist_name'],
    ))
    for trace in fig.data:
        trace.name = short_names.get(trace.name, trace.name)
    
    fig.update_layout(
        height=1200 if top_n > 30 else 600, 
        showlegend=True,
        legend=dict(
            traceorder='normal'
        )
    )
    return fig

def create_cumulative_album_chart(df, top_albums, top_n, frequency, analysis_type):
    """Create cumulative timeline for top albums, ordered by total"""
    top_album_names = top_albums.head(top_n).index
    
    album_df = df[df['master_metadata_album_album_name'].isin(top_album_names)].copy()
    
    if frequency == 'Daily':
        if analysis_type == 'Total Playtime':
            daily_data = album_df.groupby(['date_dt', 'master_metadata_album_album_name'])['hours_played'].sum().reset_index()
        else:
            daily_data = album_df.groupby(['date_dt', 'master_metadata_album_album_name']).size().reset_index(name='count')
        
        # Create cumulative sum for each album
        cumulative_data = []
        for album in top_album_names:
            album_data = daily_data[daily_data['master_metadata_album_album_name'] == album].sort_values('date_dt')
            if analysis_type == 'Total Playtime':
                album_data['cumulative'] = album_data['hours_played'].cumsum()
            else:
                album_data['cumulative'] = album_data['count'].cumsum()
            cumulative_data.append(album_data)
        
        cumulative_df = pd.concat(cumulative_data, ignore_index=True)
        x_col = 'date_dt'
        
    else:  # Monthly
        if analysis_type == 'Total Playtime':
            monthly_data = album_df.groupby(['month', 'master_metadata_album_album_name'])['hours_played'].sum().reset_index()
        else:
            monthly_data = album_df.groupby(['month', 'master_metadata_album_album_name']).size().reset_index(name='count')
        
        monthly_data['month'] = monthly_data['month'].astype(str)
        
        # Create cumulative sum for each album
        cumulative_data = []
        for album in top_album_names:
            album_data = monthly_data[monthly_data['master_metadata_album_album_name'] == album].sort_values('month')
            if analysis_type == 'Total Playtime':
                album_data['cumulative'] = album_data['hours_played'].cumsum()
            else:
                album_data['cumulative'] = album_data['count'].cumsum()
            cumulative_data.append(album_data)
        
        cumulative_df = pd.concat(cumulative_data, ignore_index=True)
        x_col = 'month'
    
    # Calculate final totals for legend ordering
    if analysis_type == 'Total Playtime':
        final_totals = cumulative_df.groupby('master_metadata_album_album_name')['cumulative'].max().sort_values(ascending=False)
    else:
        final_totals = album_df['master_metadata_album_album_name'].value_counts()
    
    legend_order = final_totals.index.tolist()
    
    fig = px.line(
        cumulative_df, 
        x=x_col, 
        y='cumulative',
        color='master_metadata_album_album_name',
        title=f'Cumulative Listening for Top {top_n} Albums',
        labels={'date_dt': "Date", 
                'cumulative': 'Cumulative Hours Played' if analysis_type == 'Total Playtime' else 'Cumulative Number of Plays',
                'master_metadata_album_album_name': 'Album'},
        category_orders={"master_metadata_album_album_name": legend_order}
    )
    
    # Shorten legend entries; hover text still shows the full album name
    for trace in fig.data:
        trace.name = truncate_label(trace.name)
    
    fig.update_layout(
        height=1200 if top_n > 30 else 600, 
        showlegend=True,
        legend=dict(
            traceorder='normal'
        )
    )
    return fig

def create_cumulative_podcasts_chart(
    podcast_df: pd.DataFrame,
    top_n: int,
    timeline_freq: str
):
    if podcast_df.empty:
        return None

    df = podcast_df.copy()

    # Compute total listening per podcast (descending)
    podcast_totals = (
        df.groupby('episode_show_name')['hours_played']
        .sum()
        .sort_values(ascending=False)
    )

    top_podcasts = podcast_totals.head(top_n).index.tolist()

    df = df[df['episode_show_name'].isin(top_podcasts)]

    # Time bucketing
    if timeline_freq == "Daily":
        df['period'] = df['date_dt'].dt.date
    elif timeline_freq == "Weekly":
        df['period'] = df['date_dt'].dt.to_period('W').dt.start_time
    elif timeline_freq == "Monthly":
        df['period'] = df['date_dt'].dt.to_period('M').dt.start_time

    # Aggregate per podcast per period
    grouped = (
        df.groupby(['episode_show_name', 'period'])['hours_played']
        .sum()
        .reset_index()
        .sort_values('period')
    )

    # Compute cumulative sum per podcast
    grouped['cumulative_hours'] = (
        grouped
        .groupby('episode_show_name')['hours_played']
        .cumsum()
    )

    fig = px.line(
        grouped,
        x='period',
        y='cumulative_hours',
        color='episode_show_name',
        title=f"Cumulative Podcast Listening — Top {top_n} Podcasts",
        labels={
            'period': 'Date',
            'cumulative_hours': 'Cumulative Hours',
            'episode_show_name': 'Podcast'
        },
        category_orders={
            'episode_show_name': top_podcasts
        }
    )

    fig.update_layout(
        height=1200 if top_n > 30 else 600
    )

    return fig


def create_cumulative_total_podcasts_chart(podcast_df: pd.DataFrame, timeline_freq: str):
    if podcast_df.empty:
        return None

    df = podcast_df.copy()

    if timeline_freq == "Daily":
        df['period'] = df['date_dt'].dt.date
    elif timeline_freq == "Monthly":
        df['period'] = df['date_dt'].dt.to_period('M').dt.start_time

    grouped = (
        df.groupby('period')['hours_played']
        .sum()
        .reset_index()
        .sort_values('period')
    )

    grouped['cumulative_hours'] = grouped['hours_played'].cumsum()

    fig = px.line(
        grouped,
        x='period',
        y='cumulative_hours',
        title="Cumulative Podcast Listening Over Time",
        labels={
            'period': 'Date',
            'cumulative_hours': 'Cumulative Hours'
        }
    )

    fig.update_traces(mode='lines')

    fig.update_layout(
        height=400,
        margin=dict(l=40, r=40, t=60, b=40)
    )

    return fig

def create_yearly_cumulative_comparison(
    df,
    timeline_freq,
    analysis_type,
    normalize=False
):
    """Compare cumulative listening across years on a normalized timeline"""

    data = df.copy()
    data['year'] = data['date_dt'].dt.year

    if timeline_freq == 'Daily':
        # Day-of-year alignment
        data['time_index'] = data['date_dt'].dt.dayofyear
        data = data[data['time_index'] <= 365]

        x_label = 'Day of Year'
    else:
        # Month-of-year alignment
        data['time_index'] = data['date_dt'].dt.month
        x_label = 'Month'

    if analysis_type == 'Total Playtime':
        grouped = (
            data.groupby(['year', 'time_index'])['hours_played']
            .sum()
            .reset_index(name='value')
        )
        base_y_label = 'Cumulative Hours Played'
        title = 'Year-over-Year Cumulative Listening (Hours)'
    else:
        grouped = (
            data.groupby(['year', 'time_index'])
            .size()
            .reset_index(name='value')
        )
        base_y_label = 'Cumulative Plays'
        title = 'Year-over-Year Cumulative Listening (Plays)'

    # Sort and cumulative sum per year
    grouped = grouped.sort_values(['year', 'time_index'])
    grouped['cumulative'] = grouped.groupby('year')['value'].cumsum()

    if normalize:
        # Normalize to percent of final year total
        grouped['final_total'] = grouped.groupby('year')['cumulative'].transform('max')
        grouped['cumulative'] = (
            grouped['cumulative'] / grouped['final_total'] * 100
        )
        y_label = '% of Year Total'
        title += ' — Normalized'
    else:
        y_label = base_y_label

    fig = px.line(
        grouped,
        x='time_index',
        y='cumulative',
        color='year',
        title=title,
        labels={
            'time_index': x_label,
            'cumulative': y_label,
            'year': 'Year'
        }
    )

    if timeline_freq == 'Monthly':
        fig.update_xaxes(
            tickmode='array',
            tickvals=list(range(1, 13)),
            ticktext=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                      'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        )

    fig.update_layout(
        height=600,
        hovermode='x unified'
    )

    return fig

def create_artist_timeline_chart(df, top_artists, top_n, frequency):
    """Show listening timeline for top artists"""
    top_artist_names = top_artists.head(top_n).index
    
    if frequency == 'Daily':
        artist_timeline = df[df['master_metadata_album_artist_name'].isin(top_artist_names)].groupby(
            ['date_dt', 'master_metadata_album_artist_name']
        ).size().reset_index(name='count')
        x_col = 'date_dt'
    else:
        artist_timeline = df[df['master_metadata_album_artist_name'].isin(top_artist_names)].groupby(
            ['month', 'master_metadata_album_artist_name']
        ).size().reset_index(name='count')
        artist_timeline['month'] = artist_timeline['month'].astype(str)
        x_col = 'month'
    
    fig = px.bar(
        artist_timeline, 
        x=x_col, 
        y='count',
        color='master_metadata_album_artist_name',
        title=f'Listening Timeline for Top {top_n} Artists'
    )
    fig.update_layout(height=600, showlegend=True)
    return fig

# ============================================================================
# DATA PROCESSING FUNCTIONS
# ============================================================================

TZ_MODE_LABELS = {
    "Auto (IP address + country)": "auto",
    "UTC (as exported)": "utc",
    "Fixed time zone": "fixed",
}
DEFAULT_GEOIP_PATH = os.environ.get("SPOTIFY_GEOIP_DB", "GeoLite2-City.mmdb")
# Download the database on first use if it isn't on disk (needed on hosts such as
# Streamlit Community Cloud). Set SPOTIFY_GEOIP_AUTODOWNLOAD=0 to turn this off.
GEOIP_AUTO_DOWNLOAD = os.environ.get("SPOTIFY_GEOIP_AUTODOWNLOAD", "1") != "0"


@st.cache_resource(show_spinner=False)
def _open_reader(resolved_path):
    return open_geoip_reader(resolved_path)


def get_geoip_reader(mmdb_path):
    """Return a GeoIP reader, downloading the database first if it isn't on disk.

    Returns None if the database is unavailable (missing and could not be
    downloaded, or `geoip2` isn't installed). Not itself cached, so a failed
    download is retried later (timezone_utils rate-limits retries) instead of
    the failure being remembered for the life of the app.
    """
    if not mmdb_path:
        return None
    resolved = find_geoip_db(mmdb_path)
    if resolved is None and GEOIP_AUTO_DOWNLOAD:
        with st.spinner("Downloading GeoIP database (first run only, can take a moment)…"):
            resolved = download_geoip_db(mmdb_path)
    return _open_reader(resolved) if resolved else None


@st.cache_data(show_spinner=False, ttl=3600, max_entries=30)
def load_and_process_chunk(_uploaded_file, file_signature, min_seconds=30,
                           tz_mode="utc", default_tz="UTC", mmdb_path=None,
                           session_id=None):
    """Load and process a single file chunk.

    `_uploaded_file` is prefixed with an underscore so Streamlit doesn't try
    (and fail) to hash it. 
    `file_signature` (name, size) stands in as the hashable cache key instead, so the 
    cache still correctly invalidates when the actual file content changes.

    `tz_mode` is "utc", "fixed" or "auto". In "auto" mode each play's IP address
    (IPv4 or IPv6) and country are used to work out the local time zone.

    `session_id` is only part of the cache key: it keeps each visitor's cached
    data separate (the cache is shared by everyone using the app).
    """
    del session_id
    del file_signature  # used only as Streamlit's cache key, not needed in body

    try:
        content = _uploaded_file.getvalue()
        df = pd.read_json(io.BytesIO(content))
        
        # Convert UTC timestamps to local (naive) time. The original UTC time is
        # kept in 'ts_utc' and the zone used for each play in 'tz_name'.
        reader = get_geoip_reader(mmdb_path) if (tz_mode == "auto" and mmdb_path) else None
        df = localize_streaming_df(df, mode=tz_mode, reader=reader, default_tz=default_tz)
        
        df['date'] = df['ts'].dt.date
        df['date_dt'] = pd.to_datetime(df['date'])
        df['month'] = df['ts'].dt.to_period('M')
        
        # Convert ms_played to seconds and filter
        df['seconds_played'] = df['ms_played'] / 1000
        df = df[df['seconds_played'] >= min_seconds]
        
        # Identify content type
        df['content_type'] = np.where(
            df['master_metadata_track_name'].notna(),
            'Music',
            'Podcast'
        )
        return df

    except Exception as e:
        st.error(f"Error processing {_uploaded_file.name}: {str(e)}")
        return pd.DataFrame()

@st.cache_data(show_spinner=False, ttl=3600, max_entries=5)
def load_data_optimized(_uploaded_files, files_signature, min_seconds=30,
                        tz_mode="utc", default_tz="UTC", mmdb_path=None,
                        session_id=None):
    """Optimized data loading with minimum play time filter.

    `_uploaded_files` is prefixed with an underscore so Streamlit doesn't try
    (and fail) to hash the list - it may contain in-memory zip-extracted
    files that aren't a type Streamlit knows how to fingerprint.
    `files_signature` (a tuple of (name, size) pairs) stands in as the
    hashable cache key instead, so the cache still correctly invalidates
    whenever the actual set of files or their contents change.
    """
    if not _uploaded_files:
        return pd.DataFrame()
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    all_dfs = []
    total_files = len(_uploaded_files)
    total_filtered = 0
    
    for i, uploaded_file in enumerate(_uploaded_files):
        status_text.text(f"Processing {uploaded_file.name} ({i+1}/{total_files})")
        df_chunk = load_and_process_chunk(
            uploaded_file,
            (uploaded_file.name, uploaded_file.size),
            min_seconds,
            tz_mode,
            default_tz,
            mmdb_path,
            session_id,
        )
        if not df_chunk.empty:
            all_dfs.append(df_chunk)
            total_filtered += df_chunk.attrs.get('filtered_short_plays', 0)
        progress_bar.progress((i + 1) / total_files)
    
    status_text.text("Combining data...")
    
    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        combined_df = combined_df.sort_values('ts').reset_index(drop=True)
        
        # Show filtering statistics
        if total_filtered > 0:
            st.sidebar.info(f"Filtered out {total_filtered:,} tracks under {min_seconds}s")
        
        status_text.text("Data loaded successfully!")
        progress_bar.empty()
        status_text.empty()
        
        return combined_df
    else:
        progress_bar.empty()
        status_text.empty()
        return pd.DataFrame()

def compute_weekday_hour_playtime(df):
    """Hours of playback in each (weekday, hour-of-day) slot as a 7x24 array.

    Row 0 = Sunday ... row 6 = Saturday; column 0 = midnight ... column 23 = 11 PM.
    `ts` marks when a play ENDED, so each play covers [ts - ms_played, ts]. A play
    that straddles an hour boundary (or several, e.g. a podcast) has its time
    split across the hours it actually occupied.
    """
    matrix = np.zeros((7, 24))
    if df is None or df.empty:
        return matrix

    end = df['ts'].reset_index(drop=True)
    ms = df['ms_played'].to_numpy(dtype='int64')
    start = end - pd.to_timedelta(ms, unit='ms')

    start_floor = start.dt.floor('h')
    end_floor = end.dt.floor('h')
    n_buckets = ((end_floor - start_floor) // pd.Timedelta(hours=1)).to_numpy() + 1

    # Expand each play into one row per hour bucket it touches.
    rep = np.repeat(np.arange(len(end)), n_buckets)
    offset = np.arange(n_buckets.sum()) - np.repeat(np.cumsum(n_buckets) - n_buckets, n_buckets)
    bucket_start = start_floor.to_numpy()[rep] + offset.astype('timedelta64[h]')
    bucket_end = bucket_start + np.timedelta64(1, 'h')

    overlap_start = np.maximum(bucket_start, start.to_numpy()[rep])
    overlap_end = np.minimum(bucket_end, end.to_numpy()[rep])
    hours = (overlap_end - overlap_start) / np.timedelta64(1, 'h')

    idx = pd.DatetimeIndex(bucket_start)
    weekday = (idx.dayofweek + 1) % 7  # pandas: Monday=0 -> shift so Sunday=0
    np.add.at(matrix, (weekday.to_numpy(), idx.hour.to_numpy()), hours)
    return matrix


@st.cache_data(show_spinner=False, ttl=3600, max_entries=10)
def precompute_aggregates(_df, date_range=None, artist_filter=None, min_seconds=30, data_key=None):
    """Precompute aggregates for both play count and playtime"""
    del data_key  # only used as part of Streamlit's cache key (since _df isn't hashed)
    filtered_df = _df.copy()

    # Keep music only for existing analysis
    filtered_df = filtered_df[filtered_df['content_type'] == 'Music']
    
    # Apply minimum seconds filter
    filtered_df = filtered_df[filtered_df['ms_played'] >= (min_seconds * 1000)]
    
    if date_range and len(date_range) == 2:
        start_date, end_date = date_range
        filtered_df = filtered_df[
            (filtered_df['date_dt'] >= pd.to_datetime(start_date)) & 
            (filtered_df['date_dt'] <= pd.to_datetime(end_date))
        ]
    
    if artist_filter:
        filtered_df = filtered_df[filtered_df['master_metadata_album_artist_name'].isin(artist_filter)]
    
    # Calculate playtime in hours for easier reading
    filtered_df['hours_played'] = filtered_df['ms_played'] / (1000 * 60 * 60)
    filtered_df['minutes_played'] = filtered_df['ms_played'] / (1000 * 60)
    
    # Daily aggregates (both count and playtime)
    daily_plays = filtered_df.groupby('date_dt').size().reset_index(name='count')
    daily_playtime = filtered_df.groupby('date_dt')['hours_played'].sum().reset_index(name='total_hours')
    daily_listens = daily_plays.merge(daily_playtime, on='date_dt')
    daily_listens = daily_listens.rename(columns={'date_dt': 'date'})
    
    # Monthly aggregates (both count and playtime)
    monthly_plays = filtered_df.groupby('month').size().reset_index(name='count')
    monthly_playtime = filtered_df.groupby('month')['hours_played'].sum().reset_index(name='total_hours')
    monthly_listens = monthly_plays.merge(monthly_playtime, on='month')
    monthly_listens['month'] = monthly_listens['month'].astype(str)
    
    # Top artists (both count and playtime)
    top_artists_count = filtered_df['master_metadata_album_artist_name'].value_counts()
    top_artists_time = filtered_df.groupby('master_metadata_album_artist_name')['hours_played'].sum().sort_values(ascending=False)
    
    # Top songs (both count and playtime)
    top_songs_count = (filtered_df.groupby(['master_metadata_track_name', 'master_metadata_album_artist_name'])
                      .size()
                      .reset_index(name='count')
                      .sort_values('count', ascending=False))
    
    top_songs_time = (filtered_df.groupby(['master_metadata_track_name', 'master_metadata_album_artist_name'])
                     ['hours_played'].sum()
                     .reset_index(name='total_hours')
                     .sort_values('total_hours', ascending=False))
    
    # Top albums (both count and playtime)
    top_albums_count = filtered_df['master_metadata_album_album_name'].value_counts()
    top_albums_time = filtered_df.groupby('master_metadata_album_album_name')['hours_played'].sum().sort_values(ascending=False)
    
    weekday_hour_hours = compute_weekday_hour_playtime(filtered_df)

    return {
        'weekday_hour_hours': weekday_hour_hours,
        'daily_listens': daily_listens,
        'monthly_listens': monthly_listens,
        'top_artists_count': top_artists_count,
        'top_artists_time': top_artists_time,
        'top_songs_count': top_songs_count,
        'top_songs_time': top_songs_time,
        'top_albums_count': top_albums_count,
        'top_albums_time': top_albums_time,
        'filtered_df': filtered_df
    }

@st.cache_data(show_spinner=False, ttl=3600, max_entries=5)
def compute_podcast_aggregates(df, date_range=None, min_seconds=30):
    """Aggregate podcast listening data"""

    podcast_df = df[df['content_type'] == 'Podcast'].copy()

    if podcast_df.empty:
        return None

    podcast_df = podcast_df[podcast_df['ms_played'] >= (min_seconds * 1000)]
    podcast_df['hours_played'] = podcast_df['ms_played'] / (1000 * 60 * 60)

    if date_range and len(date_range) == 2:
        start_date, end_date = date_range
        podcast_df = podcast_df[
            (podcast_df['date_dt'] >= pd.to_datetime(start_date)) &
            (podcast_df['date_dt'] <= pd.to_datetime(end_date))
        ]

    # Daily aggregates
    daily = (
        podcast_df.groupby('date_dt')
        .agg(
            count=('ms_played', 'size'),
            total_hours=('hours_played', 'sum')
        )
        .reset_index()
    )

    # Top podcast shows (by playtime)
    top_shows = (
        podcast_df.groupby('episode_show_name')['hours_played']
        .sum()
        .sort_values(ascending=False)
    )

    return {
        'df': podcast_df,
        'daily': daily,
        'top_shows': top_shows,
    }

def clear_cache_and_reload():
    """Clear cache, session state, and force full reload"""
    # Clear all cached data
    st.cache_data.clear()
    
    # Clear ALL session state
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    
    # Force garbage collection
    gc.collect()
    
    # Rerun the app from scratch
    st.rerun()

# ============================================================================
# MAIN APPLICATION
# ============================================================================

def render_podcast_section(df, date_range, min_seconds, timeline_freq, top_n):
    """Podcast tab content.

    Independent of the music filters (artist filter, music-only aggregates), so it
    can also be shown when no music matches the current filters.
    """
    st.subheader("🎙 Podcast Listening")

    podcast_data = compute_podcast_aggregates(df, date_range, min_seconds)

    if not podcast_data or podcast_data['df'].empty:
        st.info("No podcast listening data found.")
        return

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Podcast Plays",
            f"{len(podcast_data['df']):,}"
        )

    with col2:
        st.metric(
            "Total Listening Time",
            f"{podcast_data['df']['hours_played'].sum():.2f} hrs"
        )

    with col3:
        st.metric(
            "Unique Podcasts",
            f"{podcast_data['df']['episode_show_name'].nunique():,}"
        )

    st.subheader("Cumulative Podcast Listening")
    cum_fig = create_cumulative_total_podcasts_chart(
        podcast_data['df'],
        timeline_freq
    )
    if cum_fig:
        show_chart(cum_fig)

    st.subheader("Top Podcasts")
    top_fig = create_top_podcasts_chart(
        podcast_data['top_shows'],
        top_n=top_n
    )
    if top_fig:
        show_chart(top_fig)

    cum_podcast_fig = create_cumulative_podcasts_chart(
        podcast_data['df'],
        top_n=top_n,
        timeline_freq=timeline_freq
    )
    if cum_podcast_fig:
        show_chart(cum_podcast_fig)


def main():
    st.title("Spotify Extended Streaming History Reader")

    # Hide the date picker's built-in "Choose a date range" dropdown (Past Week, Past Month, ...). 
    # Streamlit has no option for this and those presets are relative to today's date, not the end of the data; 
    # the sidebar has its own presets instead. 
    # The calendar popover renders outside the sidebar, so this has to be a global rule. 
    # It matches the dropdown by its aria-label.
    st.html("""
    <style>
    [data-baseweb="calendar"] div:has(> [data-baseweb="form-control-container"]):has([aria-label="Choose a date range"]) {
        display: none !important;
    }
    </style>
    """)

    # Main-area slot for the loading spinner/progress bar, so they don't render inside the sidebar expander
    loading_area = st.container()

    # Collapse the load controls once data has been loaded
    # (user can still re-open the expander to change files/filters)
    controls_expander = st.sidebar.expander(
        "Load Data & Filters",
        expanded=not st.session_state.get('data_loaded', False),
    )
    with controls_expander:
        st.subheader("1. Upload Your Data")

        uploaded_files_raw = st.file_uploader(
            "Select Spotify JSON files, or just upload the zip Spotify sent you",
            type=['json', 'zip'],
            accept_multiple_files=True,
            help="Upload your Streaming_History_Audio_*.json files individually, or upload the whole export zip (e.g. my_spotify_data.zip) and we'll pull the right files out automatically."
        )

        uploaded_files = extract_audio_files_from_uploads(uploaded_files_raw) if uploaded_files_raw else []

        current_files_signature = (
            tuple((f.name, f.size) for f in uploaded_files)
            if uploaded_files else None
        )

        # Add minimum seconds filter in sidebar
        st.subheader("2. Data Filters")
        min_seconds = st.slider(
            "Minimum play time (seconds)",
            min_value=0,
            max_value=120,
            value=30,
            help="Filter out tracks played for less than this many seconds"
        )

        # Time zone settings
        st.subheader("Time Zone")
        tz_mode_label = st.radio(
            "Show times in",
            list(TZ_MODE_LABELS.keys()),
            help=(
                "Spotify exports timestamps in UTC. 'Auto' uses each play's IP address "
                "(IPv4 or IPv6) and country to work out where you were listening, using "
                "a GeoIP database stored with the app. IP addresses are only looked up "
                "inside the app and never sent to any third-party service; the only "
                "download is the database file itself."
            ),
        )
        tz_mode = TZ_MODE_LABELS[tz_mode_label]

        tz_options = sorted(available_timezones())
        default_tz = "UTC"
        mmdb_path = None

        if tz_mode in ("auto", "fixed"):
            default_tz = st.selectbox(
                "Time zone" if tz_mode == "fixed" else "Fallback time zone (e.g. your home zone)",
                tz_options,
                index=tz_options.index("UTC") if "UTC" in tz_options else 0,
                help=(
                    "Used for every play." if tz_mode == "fixed" else
                    "Used when a play's zone can't be determined from its IP address, and "
                    "the country has more than one zone."
                ),
            )

        if tz_mode == "auto":
            mmdb_path = st.text_input(
                "GeoIP database path (.mmdb)",
                value=DEFAULT_GEOIP_PATH,
                help=(
                    "Path to a GeoLite2-City.mmdb file. If it isn't there, the app "
                    "downloads it automatically the first time it's needed. Without a "
                    "database, Auto mode falls back to the country's time zone when it "
                    "only has one, otherwise to the fallback zone."
                ),
            ).strip() or None
            if get_geoip_reader(mmdb_path) is None:
                st.warning(
                    "GeoIP database not found and could not be downloaded (or `geoip2` "
                    "isn't installed) — using country and fallback zone only."
                )
                mmdb_path = None
            else:
                st.caption(
                    "This product includes GeoLite2 data created by MaxMind, "
                    "available from https://www.maxmind.com"
                )

        tz_settings = (tz_mode, default_tz, mmdb_path)

        # Mark data stale if inputs changed
        if (
            st.session_state.last_uploaded_files != current_files_signature
            or st.session_state.last_min_seconds != min_seconds
            or st.session_state.last_tz_settings != tz_settings
        ):
            st.session_state.data_stale = True



        if uploaded_files:
            total_size = sum(file.size for file in uploaded_files) / (1024 * 1024)
            st.info(f"Selected {len(uploaded_files)} files ({total_size:.1f} MB)")

            load_button = st.button(
                "Load and Process Data",
                type="primary" if st.session_state.data_stale else "secondary"
            )

            if load_button:
                with loading_area, st.spinner("Loading and processing your Spotify data..."):
                    df = load_data_optimized(
                        uploaded_files, current_files_signature, min_seconds,
                        tz_mode, default_tz, mmdb_path, st.session_state.session_id
                    )

                if df.empty:
                    st.error("No data could be loaded. Please check your files.")
                    return

                st.session_state.df = df
                st.session_state.data_loaded = True
                st.session_state.min_seconds = min_seconds

                # Persist comparison values
                st.session_state.last_uploaded_files = current_files_signature
                st.session_state.last_min_seconds = min_seconds
                st.session_state.last_tz_settings = tz_settings
                st.session_state.data_key = (
                    st.session_state.session_id, current_files_signature, min_seconds, tz_settings
                )
                st.session_state.data_stale = False

                st.rerun()

                # Show filtering info
                st.success(f"✅ Successfully loaded {len(df):,} listening records (≥{min_seconds}s plays)!")

                # Quick summary
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Date Range", f"{df['date'].min()} to {df['date'].max()}")
                with col2:
                    st.metric("Total Plays", f"{len(df):,}")
                with col3:
                    st.metric("Unique Artists", f"{df['master_metadata_album_artist_name'].nunique():,}")

    # Check if data is loaded
    if not st.session_state.get('data_loaded', False):
        st.info("""
        ## How to use this app:
        1. **Export your Spotify data** from [Spotify's Privacy Settings](https://www.spotify.com/us/account/privacy/) by 
                scrolling near the bottom of the page and checking the "**✅ Extended streaming history**" box. 
            - You may also uncheck "Account data" if it is checked. This information is not needed.
            - Click "Request data" at the bottom.
        2. **Confirm your request** in an email sent to you by Spotify.
        3. **Wait for a results email** from Spotify. 
            - This can take anywhere between a few hours and a few days.
        4. **Download the zip** Spotify emails you ("my_spotify_data.zip").
        5. **Upload the zip file directly** using the file browser in this page's sidebar on the left.
        6. **Select your time zone preference** and set a fallback time zone, if appropriate.  
        7. **Click "Load and Process Data"** to view your listening history. Additional parameters will appear and can be adjusted in the sidebar.
        
        *Your uploaded data is processed in the server's memory while you use the app. It is kept only temporarily, isn't saved to disk, and isn't shared with other visitors. The optional album cover gallery looks up album and artist names using Spotify's API.*
        """)
        return

    # Detect changes in uploaded files
    current_files_signature = (
        tuple((f.name, f.size) for f in uploaded_files) if uploaded_files else None
    )

    if (st.session_state.last_uploaded_files != current_files_signature
        or st.session_state.last_min_seconds != min_seconds
        or st.session_state.last_tz_settings != tz_settings
    ):
        st.session_state.data_stale = True

    # Get data from session state
    df = st.session_state.df

    # Filters sidebar
    st.sidebar.header("Analysis Filters")

    min_date = df['date'].min()
    max_date = df['date'].max()

    # --- Date range controls -------------------------------------------------
    # The date picker is keyed so the quick-select buttons below can set it.
    # Presets are relative to the end of the data (not today's date).
    YEAR_PLACEHOLDER = "Year…"

    # New data loaded (or first run): reset the range to the full span
    if st.session_state.get('date_range_data_key') != st.session_state.get('data_key'):
        st.session_state.date_range_input = (min_date, max_date)
        st.session_state.date_range_year = YEAR_PLACEHOLDER
        st.session_state.date_range_data_key = st.session_state.get('data_key')

    def _set_date_range(start, end):
        st.session_state.date_range_input = (max(start, min_date), min(end, max_date))
        st.session_state.date_range_year = YEAR_PLACEHOLDER

    def _set_year_range():
        year = st.session_state.date_range_year
        if year != YEAR_PLACEHOLDER:
            st.session_state.date_range_input = (
                max(date(year, 1, 1), min_date), min(date(year, 12, 31), max_date)
            )

    def _clear_year_pick():
        # Picking dates by hand means the "Year" dropdown no longer applies
        st.session_state.date_range_year = YEAR_PLACEHOLDER

    st.sidebar.date_input(
        "Date Range",
        min_value=min_date,
        max_value=max_date,
        key="date_range_input",
        on_change=_clear_year_pick,
    )
    date_range = st.session_state.date_range_input

    st.sidebar.button(
        "Full range",
        key="date_preset_full",
        on_click=_set_date_range,
        args=(min_date, max_date),
        use_container_width=True,
    )
    c1, c2 = st.sidebar.columns(2)
    c1.button("30 days", key="date_preset_30d", use_container_width=True,
              on_click=_set_date_range, args=(max_date - timedelta(days=29), max_date))
    c2.button("1 year", key="date_preset_1y", use_container_width=True,
              on_click=_set_date_range, args=(max_date - timedelta(days=364), max_date))
    # c3.button("3 years", key="date_preset_3y", use_container_width=True,
    #           on_click=_set_date_range, args=(max_date - timedelta(days=3 * 365 - 1), max_date))

    st.sidebar.selectbox(
        "Jump to a single year",
        [YEAR_PLACEHOLDER] + list(range(max_date.year, min_date.year - 1, -1)),
        key="date_range_year",
        on_change=_set_year_range,
    )

    # Written-out date range, appended to every chart title by show_chart()
    range_start, range_end = date_range if len(date_range) == 2 else (min_date, max_date)
    st.session_state.date_range_text = format_date_range(range_start, range_end)

    all_artists = (
        df.loc[
            (df['content_type'] == 'Music') &
            (df['master_metadata_album_artist_name'].notna()),
            'master_metadata_album_artist_name'
        ]
        .unique()
    )
    if len(all_artists) == 0:
        st.sidebar.warning("No music artists found in current filter.")

    selected_artists = st.sidebar.multiselect(
        "Filter by Artists",
        options=sorted(all_artists),
        help="Select specific artists or leave empty for all"
    )

    # Analysis parameters
    st.sidebar.header("Chart Settings")
    analysis_type = st.sidebar.radio(
        "Analysis Type", 
        ['Number of Plays', 'Total Playtime'],
        help="Show charts based on play count or total time played"
    )
    top_n = st.sidebar.slider("Number of Top Items", 5, 50, 15)
    timeline_freq = st.sidebar.radio("Timeline Frequency", ['Daily', 'Monthly'])

    # Clear cache button
    st.sidebar.header("System")
    if st.sidebar.button("Clear Cache & Reload"):
        clear_cache_and_reload()

    # Get min_seconds from session state
    current_min_seconds = st.session_state.get('min_seconds', 30)

    # Precompute aggregates
    aggregates = precompute_aggregates(
        df, 
        date_range, 
        selected_artists if selected_artists else None,
        current_min_seconds,
        st.session_state.get('data_key'))

    # Nothing matches the current filters (e.g. a date range with no listens):
    # stop here with a message instead of letting the charts below fail on empty data.
    if aggregates['filtered_df'].empty:
        st.warning(
            "No music plays match the current filters. Try widening the date range, "
            "clearing the artist filter, or lowering the minimum seconds. "
            "Podcast listening for the same date range is shown below."
        )
        render_podcast_section(df, date_range, current_min_seconds, timeline_freq, top_n)
        st.stop()

    # ============================================================================
    # CHART DISPLAY SECTION
    # ============================================================================

    # Display charts in tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab_heatmap = st.tabs([
        "📊 Timeline", "🎤 Top Artists", "🎵 Top Songs",
        "💽 Top Albums", 
        # "👨‍🎤 Artist Timeline",
        "🎙 Podcasts", "📋 Summary", "🎨 Top Albums - Art", "🔥 Listening Heatmap"
    ])

    with tab1:
        st.subheader("Listening Timeline")
        timeline_fig = create_timeline_chart(aggregates, timeline_freq, analysis_type)
        show_chart(timeline_fig)

        # Update stats based on analysis type
        col1, col2, col3 = st.columns(3)
        with col1:
            if analysis_type == 'Total Playtime':
                total_value = aggregates['filtered_df']['hours_played'].sum()
                st.metric("Total Playtime", f"{total_value:.2f} hours")
            else:
                total_value = len(aggregates['filtered_df'])
                st.metric("Total Plays", f"{total_value:,}")

        with col2:
            if analysis_type == 'Total Playtime':
                avg_value = aggregates['daily_listens']['total_hours'].mean()
                st.metric("Average Per Day", f"{avg_value:.2f} hours", help="(on days that you listened)")
            else:
                avg_value = aggregates['daily_listens']['count'].mean()
                st.metric("Average Plays Per Day", f"{avg_value:.2f}", help="(on days that you listened)")

        with col3:
            if analysis_type == 'Total Playtime':
                peak_data = aggregates['daily_listens'].loc[aggregates['daily_listens']['total_hours'].idxmax()]
                st.metric("Peak Listening Day", f"{peak_data['total_hours']:.2f} hours")
            else:
                peak_data = aggregates['daily_listens'].loc[aggregates['daily_listens']['count'].idxmax()]
                st.metric("Peak Listening Day", f"{peak_data['count']} plays")

        # Cumulative overall timeline
        cumulative_fig = create_cumulative_timeline_chart(aggregates, timeline_freq, analysis_type)
        show_chart(cumulative_fig)

        # Year-over-Year comparison
        st.subheader("Year-over-Year Cumulative Comparison")

        normalize_yoy = st.checkbox(
            "Normalize Year-over-Year to % of Year Total",
            help="Compare how quickly listening accumulated within each year"
        )

        yoy_fig = create_yearly_cumulative_comparison(
            aggregates['filtered_df'],
            timeline_freq,
            analysis_type,
            normalize_yoy
        )
        show_chart(yoy_fig)

    with tab2:
        st.subheader(f"Top {top_n} Artists")
        artists_fig = create_top_artists_chart(aggregates, top_n, analysis_type)
        show_chart(artists_fig)

        # Cumulative artists chart
        # st.subheader(f"Top {min(top_n, 15)} Artists")
        artist_cumulative_fig = create_cumulative_artist_chart(
            aggregates['filtered_df'],
            aggregates['top_artists_count' if analysis_type == 'Number of Plays' else 'top_artists_time'],
            top_n,
            timeline_freq,
            analysis_type
        )
        show_chart(artist_cumulative_fig)

        # Artist statistics
        col1, col2 = st.columns(2)
        with col1:
            if analysis_type == 'Total Playtime':
                top_artist = aggregates['top_artists_time'].index[0]
                top_artist_value = aggregates['top_artists_time'].iloc[0]
                st.metric("Top Artist", f"{top_artist} ({top_artist_value:.2f} hours)")
            else:
                top_artist = aggregates['top_artists_count'].index[0]
                top_artist_value = aggregates['top_artists_count'].iloc[0]
                st.metric("Top Artist", f"{top_artist} ({top_artist_value:,} plays)")

        with col2:
            unique_artists = aggregates['filtered_df']['master_metadata_album_artist_name'].nunique()
            st.metric("Unique Artists", f"{unique_artists:,}")

    with tab3:
        st.subheader(f"Top {top_n} Songs")
        songs_fig = create_top_songs_chart(aggregates, top_n, analysis_type)
        show_chart(songs_fig)

        # Cumulative songs chart
        # st.subheader(f"Top {min(top_n, 15)} Songs")
        song_cumulative_fig = create_cumulative_song_chart(
            aggregates['filtered_df'],
            aggregates['top_songs_count' if analysis_type == 'Number of Plays' else 'top_songs_time'],
            top_n,
            timeline_freq,
            analysis_type
        )
        show_chart(song_cumulative_fig)

    with tab4:
        st.subheader(f"Top {top_n} Albums")
        albums_fig = create_top_albums_chart(aggregates, top_n, analysis_type)
        show_chart(albums_fig)

        # Cumulative albums chart
        # st.subheader(f"Top {min(top_n, 15)} Albums")
        album_cumulative_fig = create_cumulative_album_chart(
            aggregates['filtered_df'],
            aggregates['top_albums_count' if analysis_type == 'Number of Plays' else 'top_albums_time'],
            top_n,
            timeline_freq,
            analysis_type
        )
        show_chart(album_cumulative_fig)

    # with tab5:
    #     st.subheader(f"Artist Listening Timeline")
    #     artist_timeline_fig = create_artist_timeline_chart(
    #         aggregates['filtered_df'], 
    #         aggregates['top_artists_count'], 
    #         min(top_n, 10),  # Limit to top 10 for clarity
    #         timeline_freq
    #     )
    #     show_chart(artist_timeline_fig)

    with tab5:
        render_podcast_section(df, date_range, current_min_seconds, timeline_freq, top_n)

    with tab6:
        st.subheader("Data Summary")

        col1, col2 = st.columns(2)

        with col1:
            st.write("**Filter Summary**")
            st.metric("Total Plays in Filter", f"{len(aggregates['filtered_df']):,}")

            total_hours = aggregates['filtered_df']['hours_played'].sum()
            st.metric("Total Playtime in Filter", f"{total_hours:.2f} hours")

            st.metric("Date Range", f"{aggregates['filtered_df']['date'].min()} to {aggregates['filtered_df']['date'].max()}")
            st.metric("Filtered Artists", f"{aggregates['filtered_df']['master_metadata_album_artist_name'].nunique():,}")

        with col2:
            st.write("**Overall Statistics**")
            st.metric("Total Listening Days", f"{aggregates['daily_listens']['date'].nunique():,}")
            st.metric("Most Active Month", f"{aggregates['monthly_listens'].loc[aggregates['monthly_listens']['count'].idxmax(), 'month']}")
            st.metric("Total Unique Songs", f"{aggregates['filtered_df']['master_metadata_track_name'].nunique():,}")

        if 'tz_name' in aggregates['filtered_df'].columns:
            st.write("**Time zones used for these plays**")
            tz_counts = (
                aggregates['filtered_df']['tz_name']
                .value_counts()
                .rename_axis("Time zone")
                .reset_index(name="Plays")
            )
            st.dataframe(tz_counts, hide_index=True, width='stretch')

        with st.expander("🔍 Verify the time zone conversion"):
            fdf = aggregates['filtered_df']
            if 'tz_source' not in fdf.columns or fdf.empty:
                st.info("Reload your data to see verification details.")
            else:
                st.write("**1. How each play's time zone was decided**")
                st.caption(
                    "Most plays should say 'IP address'. Lots of 'fallback zone' means "
                    "the GeoIP database isn't being used."
                )
                src = fdf['tz_source'].value_counts().rename_axis("Method").reset_index(name="Plays")
                src["Share"] = (src["Plays"] / src["Plays"].sum() * 100).round(1).astype(str) + "%"
                st.dataframe(src, hide_index=True, width='stretch')

                st.write("**2. Country → time zone**")
                st.caption("Do these match where you actually were when you listened?")
                cz = (
                    fdf.groupby(['conn_country', 'tz_name', 'tz_source']).size()
                    .reset_index(name="Plays")
                    .sort_values("Plays", ascending=False)
                    .rename(columns={'conn_country': 'Country', 'tz_name': 'Time zone', 'tz_source': 'Method'})
                )
                st.dataframe(cz, hide_index=True, width='stretch')

                st.write("**3. Sample plays, UTC vs local**")
                st.caption(
                    "Ten plays spread across your history. The offset should change with "
                    "daylight saving time and when you travel."
                )
                idx = np.linspace(0, len(fdf) - 1, min(10, len(fdf))).astype(int)
                sample = fdf.iloc[idx].copy()
                sample["UTC offset (h)"] = (sample['ts'] - sample['ts_utc']).dt.total_seconds() / 3600
                st.dataframe(
                    sample[['master_metadata_track_name', 'ts_utc', 'ts', 'UTC offset (h)', 'tz_name', 'conn_country']]
                    .rename(columns={
                        'master_metadata_track_name': 'Track', 'ts_utc': 'UTC time',
                        'ts': 'Local time', 'tz_name': 'Time zone', 'conn_country': 'Country',
                    }),
                    hide_index=True, width='stretch',
                )

                st.write("**4. When do you listen? UTC vs local hour of day**")
                st.caption(
                    "The local-time bars should show your quiet hours overnight (roughly "
                    "2-6 AM) and activity during your waking day. The UTC bars will be "
                    "shifted by your offset. If local looks more sensible than UTC, "
                    "the conversion is working."
                )
                hours = pd.DataFrame({
                    'UTC': fdf['ts_utc'].dt.hour.value_counts().reindex(range(24), fill_value=0),
                    'Local time': fdf['ts'].dt.hour.value_counts().reindex(range(24), fill_value=0),
                })
                hours.index.name = 'Hour'
                hours_long = hours.reset_index().melt(id_vars='Hour', var_name='Time zone', value_name='Plays')
                hour_fig = px.bar(
                    hours_long, x='Hour', y='Plays', color='Time zone', barmode='group',
                    title='Plays by hour of day',
                )
                hour_fig.update_xaxes(dtick=1)
                hour_fig.update_layout(height=400)
                show_chart(hour_fig)
    
    with tab7:
        st.subheader("🎨 Top Albums - Cover Gallery")
        
        # # Show setup instructions
        # from spotify_api import show_auth_instructions
        # show_auth_instructions()
        
        # Initialize Spotify client (using Client Credentials for public data)
        sp = get_spotify_client(use_oauth=False)
        
        if sp is None:
            st.error("⚠️ Spotify API credentials not configured or invalid.")
        else:
            # st.success("✅ Spotify API connected (public data mode)!")
            
            # Integrate option to choose between play count and playtime for album ranking
            album_ranking_method = analysis_type
            
            # Get top albums for cover search based on selected method
            cover_top_n = st.slider(
                "**Number of albums to search for:**",
                min_value=10,
                max_value=500,
                value=10,
                step=10
            )
            
            # Get albums data based on selected ranking method
            with st.spinner("Preparing album list..."):
                albums_df = get_albums_for_cover_search(aggregates, top_n=cover_top_n, ranking_method=album_ranking_method)
            
            if len(albums_df) == 0:
                st.warning("No albums found in your listening history.")
            else:
                # Determine which value column exists
                if 'hours' in albums_df.columns:
                    value_label = 'hours'
                else:
                    value_label = 'plays'
                    
                # st.info(f"Found {len(albums_df)} unique albums to search for (ranked by {album_ranking_method.lower()}).")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    search_button = st.button(f"🔍 Search Covers of Your Top Albums by {album_ranking_method.lower()}", type="primary")
                
                with col2:
                    display_mode = st.radio("Display Mode", ["Grid", "Carousel"])
                
                if search_button:
                    with st.spinner("Searching Spotify for album covers..."):
                        albums_with_covers = batch_search_album_covers(
                            sp, 
                            albums_df,
                            artist_col='artist',
                            album_col='album',
                            track_uri_col='track_uri',
                            batch_size=5
                        )
                        st.session_state.albums_with_covers = albums_with_covers
                        # Clear any previously generated zip data when new search is performed
                        if 'zip_data' in st.session_state:
                            del st.session_state.zip_data
                
                # Display results if we have them
                if 'albums_with_covers' in st.session_state:
                    if display_mode == "Grid":
                        display_album_grid(
                            st.session_state.albums_with_covers,
                            cover_col='cover_url',
                            title_col='album',
                            artist_col='album_artists_formatted',  # All album artists formatted
                            fallback_artist_col='artist',  # Original track artist as fallback
                            plays_col=value_label,
                            url_col='spotify_album_url',
                            cols=5
                        )
                    else:
                        display_album_carousel(
                            st.session_state.albums_with_covers,
                            cover_col='cover_url',
                            title_col='album',
                            artist_col='album_artists_formatted',  # All album artists formatted
                            fallback_artist_col='artist',  # Original track artist as fallback
                            plays_col=value_label,
                            url_col='spotify_album_url',
                            height=200
                        )
                    
                    # Show statistics
                    found_covers = st.session_state.albums_with_covers['cover_url'].notna().sum()
                    st.info(f"Found {found_covers} album covers out of {len(st.session_state.albums_with_covers)} searched.")
                    
                    # Download buttons
                    if found_covers > 0:
                        # CSV download button
                        csv = st.session_state.albums_with_covers.to_csv(index=False)
                        st.download_button(
                            label="📥 Download album data as CSV file",
                            data=csv,
                            file_name="spotify_albums_with_covers.csv",
                            mime="text/csv"
                        )
                        
                        # Zip download button - only creates zip when clicked
                        if st.button("📦 Prepare to Download Album Images"):
                            with st.spinner("Downloading and packaging album covers... This may take a moment."):
                                zip_data = create_album_covers_zip(
                                    st.session_state.albums_with_covers,
                                    cover_col='cover_url',
                                    title_col='album',
                                    artist_col='album_artists_formatted'
                                )
                                if zip_data:
                                    st.session_state.zip_data = zip_data
                                    st.success("✅ ZIP file ready for download!")
                        
                        # Show download button if zip data is prepared
                        if 'zip_data' in st.session_state:
                            st.download_button(
                                label="📦 Download Album Images ZIP",
                                data=st.session_state.zip_data,
                                file_name=f"top_{found_covers}_spotify_albums_({range_start}_\u2013_{range_end}).zip",
                                mime="application/zip",
                                type="primary",
                                key="download_zip"
                            )

    with tab_heatmap:
            st.subheader("🔥 When Do You Listen?")
    
            heat = aggregates['weekday_hour_hours']
            fdf_heat = aggregates['filtered_df']
    
            if heat.sum() == 0:
                st.info("No listening data in the current filter.")
            else:
                utc_only = (
                    'tz_source' in fdf_heat.columns
                    and fdf_heat['tz_source'].eq('UTC mode (no conversion)').all()
                )
                st.caption(
                    f"Total hours of music played in each day-and-hour slot, using "
                    f"{'UTC' if utc_only else 'local'} time. Plays that cross an hour "
                    "boundary are split between the hours they covered. Respects the "
                    "date range and artist filters in the sidebar."
                )
    
                week_start_label = st.radio(
                    "Week runs",
                    ["Monday – Sunday", "Sunday – Saturday"],
                    horizontal=True,
                    key="heatmap_week_start",
                )
                week_start = "Monday" if week_start_label.startswith("Monday") else "Sunday"
    
                show_chart(create_weekday_hour_heatmap(heat, week_start=week_start))
    
                show_highlight_metrics(heat)
    
                total_hours = aggregates['filtered_df']['hours_played'].sum()
                st.metric("Total Playtime in Filter", f"{total_hours:.2f} hours")
    
                with st.expander("View as 3D surface"):
                    st.caption(
                        "Peaks are your busiest day-and-hour slots; valleys are quiet ones. "
                        "Drag to rotate, scroll to zoom. The 2D heatmap above is easier to read "
                        "exact values from. This is mainly for shape/impact."
                    )
                    show_chart(create_3d_weekday_hour_heatmap(heat, week_start=week_start))

                with st.expander("View as 3D bars"):
                    st.caption(
                        "The same data as bars: height and colour both show hours played, so "
                        "your busiest day-and-hour slots stand tallest. Slots with no listening "
                        "are left empty. Drag to rotate, scroll to zoom."
                    )
                    show_chart(create_3d_bar_weekday_hour_heatmap(heat, week_start=week_start))
    
                # Hour-of-day and day-of-week totals
                st.subheader("Totals by hour and by day")
                
                # Toggle for the average line
                show_avg_lines = st.toggle(
                    "Show average line", 
                    value=False,
                    help="Overlay a dashed red line showing the average hours played per hour/day slot."
                )
                
                col1, col2 = st.columns(2)
                with col1:
                    show_chart(
                        create_hour_of_day_chart(heat, show_avg=show_avg_lines), 
                        use_container_width=True
                    )
                with col2:
                    show_chart(
                        create_day_of_week_chart(heat, week_start=week_start, show_avg=show_avg_lines), 
                        use_container_width=True
                    )
    
                st.subheader("Listening distribution across the day")
                st.markdown(
                    ":green[**KDE (kernel density estimate)**]",
                    help="**How to read this:** a smoothed curve of when your listening time happens.  \n"
                        "The y-axis is **probability density per hour**; the area under the curve sums to 1 "
                        "(100% of listening time), so a taller point means listening time concentrates there. "
                        "The curve wraps across midnight, so quiet overnight hours appear as a genuine dip, not an edge artifact."
                )
                kde_smoothing = st.slider(
                    "Smoothing",
                    min_value=0.75, max_value=3.0, value=1.5, step=0.25,
                    format="%.2fx",
                    help="1.00x is the automatic setting. Lower values show more detail "
                         "(and more noise); higher values give a smoother curve.",
                    key="kde_smoothing",
                )
                show_chart(create_hour_kde_chart(fdf_heat, bw_adjust=kde_smoothing))
    

# Initialize session state variables if they don't exist
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'df' not in st.session_state:
    st.session_state.df = None

if 'data_stale' not in st.session_state:
    st.session_state.data_stale = True
if 'last_min_seconds' not in st.session_state:
    st.session_state.last_min_seconds = None
if 'last_uploaded_files' not in st.session_state:
    st.session_state.last_uploaded_files = None
if 'last_tz_settings' not in st.session_state:
    st.session_state.last_tz_settings = None
if 'data_key' not in st.session_state:
    st.session_state.data_key = None
if 'session_id' not in st.session_state:
    # Random per-visitor id. Mixed into every cache key so one visitor's cached
    # data can never be served to another (st.cache_data is shared server-wide).
    st.session_state.session_id = uuid.uuid4().hex


if __name__ == "__main__":
    main()
