import colorsys

def id_to_color(track_id: int) -> tuple[int, int, int]:
    """Generate a stable BGR color for each tracking ID."""
    hue = (track_id * 0.618033988749895) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return (int(blue * 255), int(green * 255), int(red * 255))
