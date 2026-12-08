import streamlit.components.v1 as components

from app.components.style import BLUE, ORANGE


def virtual_hand(label: int, replay: int) -> None:
    """Pure local SVG/CSS simulation; the predicted hand's fingers curl once per replay."""
    hands = []
    for side in [0, 1]:
        active = side == label
        color = (BLUE if side == 0 else ORANGE) if active else "#d5dbe2"
        fingers = "".join(
            f'<rect class="finger" x="{45 + i * 22}" y="20" width="18" height="85" rx="9" '
            f'style="animation-delay:{i * .07}s"/>'
            for i in range(4)
        )
        thumb_x = 17 if side == 1 else 139
        thumb_rot = -25 if side == 1 else 25
        name = "Left" if side == 0 else "Right"
        hands.append(
            f'<div class="hand {"active" if active else ""}"><svg viewBox="0 0 180 200" '
            f'role="img" aria-label="{name} simulated hand"><g fill="{color}">{fingers}'
            f'<rect x="40" y="80" width="98" height="100" rx="30"/>'
            f'<rect x="{thumb_x}" y="91" width="24" height="70" rx="12" '
            f'transform="rotate({thumb_rot} {thumb_x + 12} 120)"/></g></svg>'
            f'<p>{name.upper()}</p></div>'
        )
    components.html(
        f"""<style>
    body{{margin:0;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
         color:#52606d;background:transparent}}
    .stage{{display:flex;justify-content:center;gap:40px;padding:10px 0}}
    .hand{{width:140px;text-align:center}} .hand p{{margin:4px 0 0;font-weight:700;
         font-size:12px;letter-spacing:.08em}}
    .active p{{color:#1f2933}}
    .finger{{transform-box:fill-box;transform-origin:bottom}}
    .active .finger{{animation:close 1.2s ease-in-out forwards}}
    @keyframes close{{0%{{transform:scaleY(1)}}100%{{transform:scaleY(.28)}}}}
    @media(prefers-reduced-motion:reduce){{.active .finger{{animation:none;transform:scaleY(.28)}}}}
    </style><div class="stage" data-replay="{replay}">{''.join(hands)}</div>""",
        height=210,
    )
