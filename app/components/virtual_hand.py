import streamlit.components.v1 as components


def virtual_hand(label: int, replay: int):
    # Pure local SVG/CSS simulation; the chosen fingers curl once per replay.
    hands = []
    for side in [0, 1]:
        active = side == label
        fingers = "".join(
            f'<rect class="finger" x="{45+i*22}" y="20" width="18" height="85" rx="9" style="animation-delay:{i*.07}s"/>'
            for i in range(4)
        )
        hands.append(
            f'<div class="hand {"active" if active else ""}"><svg viewBox="0 0 180 210" role="img" aria-label="{"Left" if side == 0 else "Right"} simulated hand"><g fill="{ "#21796c" if active else "#a8b5bd"}">{fingers}<rect x="40" y="80" width="98" height="100" rx="30"/><rect x="17" y="91" width="24" height="70" rx="12" transform="rotate(-25 30 120)"/></g></svg><p>{"LEFT" if side == 0 else "RIGHT"}</p></div>'
        )
    components.html(
        f"""<style>
    body{{font-family:system-ui;color:#24343c}}.stage{{display:flex;justify-content:center;gap:48px}}
    .hand{{width:170px;text-align:center}}.finger{{transform-box:fill-box;transform-origin:bottom}}
    .active .finger{{animation:close 1.4s ease-in-out forwards}}
    @keyframes close{{0%{{transform:scaleY(1)}}100%{{transform:scaleY(.28)}}}}
    @media(prefers-reduced-motion:reduce){{.active .finger{{animation:none;transform:scaleY(.28)}}}}
    </style><div class="stage" data-replay="{replay}">{''.join(hands)}</div>""",
        height=270,
    )
