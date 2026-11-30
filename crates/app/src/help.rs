//! Help screen: keyboard and mouse, a short guide per screen, and About: versions, the licences of every bundled
//! model and table with what is known about their training data (texts from `crates/*/models/`), and of the fonts
//! (`fonts/`).

use eframe::egui;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Page {
    Keys,
    Library,
    Editor,
    Lab,
    Camera,
    Live,
    Export,
    Settings,
    About,
}

impl Page {
    pub fn parse(s: &str) -> Option<Page> {
        PAGES
            .iter()
            .find(|p| p.1.eq_ignore_ascii_case(s) || p.2 == s)
            .map(|p| p.0)
            // the Capture page went into Camera's
            .or((s == "capture").then_some(Page::Camera))
    }
}

/// Page, title, hook name.
const PAGES: [(Page, &str, &str); 9] = [
    (Page::Keys, "Keyboard and mouse", "keys"),
    (Page::Library, "Library", "library"),
    (Page::Editor, "Editor", "editor"),
    (Page::Lab, "Effects", "lab"),
    (Page::Camera, "Camera", "camera"),
    (Page::Live, "Live", "live"),
    (Page::Export, "Export", "export"),
    (Page::Settings, "Settings", "settings"),
    (Page::About, "About", "about"),
];

/// The shortcuts' modifier: egui's `command`, which egui-winit takes from Cmd on macOS, Ctrl elsewhere.
#[cfg(target_os = "macos")]
macro_rules! cmd {
    () => {
        "Cmd"
    };
}
#[cfg(not(target_os = "macos"))]
macro_rules! cmd {
    () => {
        "Ctrl"
    };
}

/// Where, keys, what.
const KEYS: [(&str, &str, &str); 25] = [
    ("Viewers", "Drag", "Look around (360 views)"),
    (
        "Viewers",
        "Drag (picking a subject)",
        "Draw a box around the subject to track (Narrow, or Linear with Dewarp)",
    ),
    ("Viewers", "Scroll", "Zoom: narrower or wider field of view"),
    ("Viewers", "Double-click", "Reset the view"),
    ("Player", "Space", "Play / pause"),
    ("Player", "← / →", "One frame back / forward"),
    ("Player", "Shift+← / →", "One second back / forward"),
    (
        "Player",
        "Click (tracking on, paused)",
        "Track the person or animal there (those found are boxed)",
    ),
    ("Plain videos", "Space", "Play / pause"),
    (
        "Camera",
        "Space",
        "Press the shutter (no field or button focused)",
    ),
    ("Editor", "Space", "Play / pause"),
    ("Editor", "S", "Split the clip at the playhead"),
    ("Editor", "Delete", "Delete the selected clip"),
    (
        "Editor",
        "K",
        "Reframing key at the playhead from the viewer's view",
    ),
    ("Editor", concat!(cmd!(), "+Z"), "Undo"),
    (
        "Editor",
        concat!(cmd!(), "+Shift+Z, ", cmd!(), "+Y"),
        "Redo",
    ),
    ("Editor", "← / →", "Playhead one frame back / forward"),
    (
        "Editor",
        "Shift+← / →",
        "Playhead one second back / forward",
    ),
    ("Library", "Click", "Select an item"),
    (
        "Library",
        concat!(cmd!(), "+click"),
        "Add an item to the selection or take it out",
    ),
    (
        "Library",
        "Shift+click",
        "Select the range from the last click",
    ),
    (
        "Library",
        "Double-click",
        "Open the item (a camera's once downloaded, a card's straight from the card)",
    ),
    (
        "Window",
        "Tab, then Space or Enter",
        "Move to a place on the rail and open it",
    ),
    (
        "Window",
        "Drop a file",
        "Open it (on Edit: a recording onto the timeline, a music file as the music)",
    ),
    (
        "Window",
        concat!(cmd!(), "+Plus / ", cmd!(), "+Minus / ", cmd!(), "+0"),
        "Make the interface larger / smaller / normal",
    ),
];

/// Per screen: paragraphs.
fn guide(p: Page) -> &'static [&'static str] {
    match p {
        Page::Library => &[
            concat!(
                "The Library shows the recordings and photos of the x5desk folder, the export folder and the recent \
                 list, and those on the camera (all, or those not downloaded) and on a mounted card, by day. Pick one \
                 for its details and actions on the right (",
                cmd!(),
                "+click and Shift+click pick several); a file's menu (right click) exports it or adds it to the \
                 editor. Double-click or Open shows it, and ‹ Library goes back. Open file… or a drop on the window \
                 opens any X5 recording (.insv, .lrv) or photo (.jpg, .insp); the files of one recording (both \
                 lenses, the proxy) open together, whichever you pick."
            ),
            "The viewer stitches the two lenses live. View: pick Tiny Planet, Wide, Linear or Narrow, or show the \
             whole sphere (equirect). Drag to look around, scroll or use Zoom for the field of view, double-click to \
             reset. Dewarp, on the picture, straightens the lines that bend at the edges of Wide and Linear; Narrow is \
             always straight. Stabilization follows the camera's gyro: off, free, horizon lock, direction lock or \
             forward, with a smoothing time. Forward looks along the direction of travel rather than where the camera \
             points (on a helmet, where the head turns); it first analyzes the whole clip's motion (the line says how \
             far), and keeps the horizon lock's heading while standing.",
            "When the full resolution falls behind, playback switches to the proxy. Paused, the frame shows with the \
             AI seam (RAFT); while playing too, every few frames as the GPU allows (Flow seams while playing, in the ⋯ \
             menu beside the volume, with the proxy and the statistics; the template seam once the GPU can't keep \
             up).",
            "Export… opens the Export sheet over the Viewer with the file and the current view. Grab still makes a \
             JPEG of the frame as shown (the view, or the 360 frame with the whole sphere showing) at once, with the \
             JPEG quality and noise reduction set under Still of this frame in the sheet; once it is written its name \
             shows over the picture for a few seconds, with Show in folder (a failure in red).",
            "Follow a subject: Pick a subject, then click a person or animal on a paused frame (those found show \
             boxed; a click elsewhere looks closer around it for one the boxes missed), or draw a box around a subject \
             in Narrow or in Linear with Dewarp. It is tracked from that frame to the end on the AI models (loaded on \
             first use, a minute's warm-up the first time); the band under the seek bar shows it followed (light \
             gray), missing (dimmer, dashed) or lost (red: draw a new box); hover it for tracked, checked by the \
             detector or found again. Then the view follows it, and a flat export takes that follow view.",
            "Auto framing: the view follows the clip's main subject (people first, then animals, sports gear, \
             vehicles; never the rider or whoever holds the camera; while riding, only people close by), and where \
             none wins the direction of travel. The first time it analyzes the whole clip (the line says how far); \
             untick it and tick it again without a new analysis. A flat export takes it too.",
            "Blur faces and Blur license plates preview the export's privacy blur on the paused frame. Auto edit makes \
             an editor timeline of the clip's highlights, framed automatically; every highlight mark set while \
             recording is among them. The marks show as white ticks on the seek bar.",
            "Search pictures ranks the recordings of the x5desk folder and the recent list by how well their pictures \
             match the words, best first, with the match beside each; Any tag keeps only those with a tag (night, \
             ride, road, city, forest, water, snow, indoor, people). The first search looks at a few frames of every \
             recording on the AI models (under a second each, once: the result is kept in the cache); from then on the \
             tiles show each recording's tags, and ≈ marks one that looks like another (hover for which). With the \
             camera's or a card's items showing, the field searches their names.",
        ],
        Page::Editor => &[
            "Edit on the rail holds the editor. Drag recordings from Media onto the timeline, or double-click one to \
             append it (Media lists the timeline's recordings, then the Library's recent and downloaded ones; + adds \
             a file). Trim clips at their edges, split them at the playhead (S), reorder them by dragging, delete the \
             selected one (Delete); a clip's menu (right click) moves, splits, duplicates or deletes it. Click the \
             project's name for New, Open, Save and Save as.",
            "The inspector's tabs work on the selected clip. Clip: in and out, speed and its ramps, a freeze frame, \
             reverse. Reframe: a lens preset (Tiny Planet, Wide, Linear, Narrow) with Dewarp, yaw, pitch, roll and \
             zoom, as in the Viewer; K or Add key at playhead keeps the view as a key, and keys ease between views. \
             Under them: keys on the clip or the timeline, the camera movement presets, and the whole edit's \
             stabilization.",
            "Color: a look (ours or an imported .cube) and adjustments per clip, each with a button that puts it on \
             every clip. Audio: the clip's volume, its points and mute; the music for the whole edit, which ducks \
             under the clips' audio; a wind filter and voice denoise. Effects: the effects on the clip's recording \
             (see Effects) and, under Overlays, text, a PNG sticker or watermark, a nadir patch over the tripod.",
            "Undo and redo cover every step. Flat | 360 previews the view or the 360 frame; the preset beside it is \
             the one the viewer frames for, with the optical-flow seam switch. Export… opens the Export sheet for the \
             timeline. A new project starts with the wind filter and denoise you set last.",
            "AI: on the Reframe tab, Follow a subject and draw a box around it in the viewer; it is followed from the \
             playhead to the clip's end and the clip gets keys that keep it in view (its tracking states show along \
             the clip's bottom, as under the Viewer's seek bar). Key the clip by auto framing keys the whole clip \
             along its auto framing instead (its main subject, else the direction of travel). A recording's menu in \
             Media (right click) has Auto edit: its highlights, framed automatically, onto the timeline, each \
             highlight mark among them (marks show as white ticks on the clips). With Auto edit music chosen under \
             Media, the music plays under them, ducked under their audio, and the cuts land on its beats.",
        ],
        Page::Lab => &[
            "Effects is the last tab of Edit's inspector and works on the selected clip's recording: the range starts \
             as the clip's stretch of it and follows when you select or trim a clip (The clip's puts it back after you \
             change it). Pick an effect, set its range and parameters; Preview shows what it makes at the range's out \
             point (the editing presets: four moments through their views); click the preview to see it large in the \
             viewer, and the viewer to go back. Export… opens the Export sheet for the effect.",
            "The passes (Empty Scene, Light Trails, Frame Stack, Frame Delay, Freeze Trail, Echo Trail, Planet Pair, \
             New Sky) export as 360 videos. Those that need a still camera check the gyro and warn when it turned; \
             they stitch with the direction lock. The editing presets (Stop Motion, Orbit Lapse, Roll Lapse, Subject \
             Framing, Subject Spin, Pull Out, Dolly Zoom, Passing Vehicle) export flat, go onto the timeline's end \
             (Add to timeline) or take the clip's place (Replace the clip).",
            "New Sky finds the sky with a segmentation network and puts a gradient or a 360 picture of yours \
             (Picture…: an equirect JPEG or PNG, such as a 360 photo) in its place, fixed to the world as the camera \
             turns; Match the scene pulls its color and brightness towards the sky it replaces. Night skies, white \
             skies over white walls, wires and leaves against the sky are where it misses.",
            "Freeze Trail, Echo Trail and the subject presets follow a subject tracked in that recording, on the \
             Reframe tab (Follow a subject) or in the Viewer; Passing Vehicle takes the vehicles overtaking close by \
             that auto framing found (Key the clip by auto framing, or Auto framing in the Viewer). With Blur faces or \
             Blur license plates on in the Export sheet, a pass blurs them before the effect runs.",
        ],
        Page::Camera => &[
            "Connect the X5 by USB and choose Android App on the camera's USB menu (app mode). With Auto-connect on \
             it connects by itself; until it does, the screen says what is happening, shows the last error and the \
             ways to connect (USB, Wi-Fi, Bluetooth). The header shows the link, firmware, clock, battery, card space \
             and the time left. The camera chip at the foot of the rail shows the link and battery on every screen, \
             the battery in red when low.",
            "The live preview is stitched live in the Viewer's lens presets, with Dewarp; Level straightens the \
             horizon, Smooth keeps the camera's pace, and ⋯ shows the statistics or stops the preview. Webcam Mode \
             (UVC) shows the camera's own equirect or flat picture instead (Linux only).",
            "Pick a mode (Video, PureVideo, Photo and Timelapse first, up to two rows of cards as the window allows, \
             the others under More modes), then press the shutter or the Space bar: it takes a photo or starts and \
             stops a recording or timelapse, with what still fits beneath it; the self-timer counts down here. \
             Highlight flags the moment in a recording: auto edit always keeps it. The settings come from the camera \
             itself, for the mode on, with the values it allows; the rest are under More settings. Settings not yet \
             checked on a real X5 are marked untested.",
            "ⓘ shows the camera's details: model, firmware, serial, clock (every USB or Wi-Fi connect sets it to \
             this computer's, Sync time on demand), the camera's Wi-Fi name and password, and the SD card format. \
             Bluetooth and Wi-Fi, also there: Bluetooth (scan, connect, pair, wake from standby, read the access \
             point) and Wi-Fi station mode (the camera joins your network, then x5desk connects to it there). The \
             X5 ignores Bluetooth while it is connected by USB: use USB then.",
            "The camera's album is in the Library (Insta360 X5: Album, Not downloaded), each recording or photo one \
             item (its lens files, proxy and raw together; an AEB shot's brackets too). Download copies the picked \
             items into the download folder, four connections at a time; a stopped download resumes where it stopped, \
             also after a restart (Activity › Downloads). Favorite and Delete act on the camera after a confirmation.",
            "Mass storage: when the X5 is plugged in as a USB disk (or its card is in a reader) and the desktop mounts \
             it, it shows in the Library under Card reader. Import copies the picked items into the download folder; \
             an interrupted import resumes.",
        ],
        Page::Live => &[
            "Live is Stream on the rail. Send a source live: the player (its view or the 360 picture), the camera's \
             live preview, or its Webcam Mode.",
            "RTMP: enter the server URL and stream key, choose resolution, frame rate and bitrate, then go live. OBS: \
             add the x5desk source in OBS (plugin x5desk-obs.so); frames arrive without copies. PipeWire camera: \
             other apps see x5desk as a camera. OBS and the PipeWire camera are Linux only.",
            "The outputs keep running while the window is hidden or minimized.",
        ],
        Page::Export => &[
            "Export… in the Viewer, the Library, Edit's bar or its Effects tab opens the Export sheet over that \
             screen. Pick a preset (the default one is marked), or Custom… for the output (360 or flat), size, codec \
             (H.265 8 or 10-bit, H.264), bitrate or constant quality, and frame rate; then the range: the whole clip, \
             or in to out.",
            "360 exports carry spherical metadata; flat ones follow the view. Options: a look and adjustments, \
             optical-flow seams (RAFT), color matching between the lenses, stabilization, privacy blur of faces and \
             license plates (plates are found on the vehicles the detector sees), and a wind filter and voice denoise \
             of the audio. Still of this frame sets Grab still's JPEG quality and noise reduction (as strong as the \
             frame is noisy: night footage gets cleaner, daylight stays as it is) and grabs the 360 frame or the \
             view. Save as names the file and its folder; a name in use gets a number, nothing is replaced.",
            "The footer estimates the size from the bitrate, the audio's (the camera's AAC as it is copied, or the \
             filtered mix as it is encoded) and the length (none at constant quality; how much of it is audio), shows \
             the disk's free space (in red when the file would not fit), and gives a time once an export like it has \
             run since x5desk started. Export queues the job and closes the sheet; Cancel, the close button and Escape \
             close it and put back what you changed in it.",
            "Activity on the rail counts the jobs running and waiting and lists them, run one after another: each \
             one's progress, speed and time left, Cancel; Retry or Remove for a failed one; Show in folder and Open \
             (in the Library) for a finished one; Clear finished.",
            "Export keeps what you set: the next sheet and the next start show the settings as you left them. \
             The range, the view and the stabilization come with each file from the player; a blur previewed in the \
             player turns that blur on for its export. The folder you pick is kept with Export too.",
        ],
        Page::Settings => &[
            "The download folder (camera downloads and card imports), the default export preset (marked in the Export \
             sheet, which starts with it until you export with a setting changed there; picking one also sets the \
             sheet to its format), the audio output of the player, the live outputs and the editor's preview, and the \
             thumbnail cache's limit and clearing.",
            "Graphics shows the shared device (Vulkan on Linux, Metal on macOS): decode, encode and DMA-BUF export \
             capabilities, and where the driver reports how each decode ended (NVIDIA), the pictures decoded again \
             and recovered. The client id is what the camera remembers when you allow this computer on it.",
            "With two GPUs x5desk runs on the faster one, or on the other when the faster one doesn't come up \
             (Graphics then says why). To choose, start it as x5desk --gpu <name or number>, e.g. x5desk --gpu \
             radeon; x5desk --gpu list lists the GPUs with their numbers and what they decode and encode. x5desk \
             mcp takes --gpu too.",
            #[cfg(not(target_os = "macos"))]
            "Settings are kept in ~/.config/x5desk; thumbnails and what the library search saw in ~/.cache/x5desk.",
            #[cfg(target_os = "macos")]
            "Settings are kept in ~/Library/Application Support/x5desk; thumbnails and what the library search saw in \
             ~/Library/Caches/x5desk.",
        ],
        Page::Keys | Page::About => &[],
    }
}

/// A bundled model or table: name, where it serves, licence, copyright and source, what is known about its data,
/// licence text.
struct Model(
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
);

const MODELS: [Model; 11] = [
    Model(
        "RAFT-small",
        "seam flow (stitch)",
        "BSD-3-Clause",
        "torchvision weights Raft_Small_Weights.C_T_V2, exported to ONNX; Copyright (c) Soumith Chintala 2016",
        "⚠ Trained on FlyingChairs and FlyingThings3D, synthetic datasets the University of Freiburg provides for \
         research only (\"Any commercial use is prohibited\"); the weights are published under BSD-3-Clause by \
         torchvision, which notes that pre-trained weights may carry their training data's terms. Check the datasets' \
         terms before any commercial use.",
        include_str!("../../stitch/models/LICENSE-torchvision"),
    ),
    Model(
        "YOLOX-nano",
        "subject detection (track)",
        "Apache-2.0",
        "Megvii-BaseDetection/YOLOX release 0.1.1rc0; Copyright (c) 2021-2022 Megvii Inc.",
        "Trained on COCO 2017.",
        include_str!("../../track/models/LICENSE-yolox"),
    ),
    Model(
        "VitTrack",
        "single-subject tracking (track)",
        "Apache-2.0",
        "OpenCV model zoo, object_tracking_vittrack_2023sep (Pengyu Liu, GSoC 2023)",
        "⚠ The zoo does not name its training data; its contributor's training configuration trains on LaSOT, \
         GOT-10k, COCO 2017 and TrackingNet, and GOT-10k is released under CC BY-NC-SA 4.0 (research use; commercial \
         use only by arrangement with its authors). The weights are published under Apache-2.0. Check the datasets' \
         terms before any commercial use.",
        include_str!("../../track/models/LICENSE-vittrack"),
    ),
    Model(
        "YuNet",
        "face detection for the privacy blur (track)",
        "MIT",
        "OpenCV model zoo, face_detection_yunet_2023mar; Copyright (c) 2020 Shiqi Yu",
        "⚠ Trained on WIDER FACE, released under CC BY-NC-ND (non-commercial); the weights are published under MIT \
         by their authors. Check the dataset's terms before any commercial use.",
        include_str!("../../track/models/LICENSE-yunet"),
    ),
    Model(
        "YOLOX-nano license plates",
        "license plate detection for the privacy blur (track)",
        "Apache-2.0 (YOLOX)",
        "This project's fine-tune of Megvii-BaseDetection/YOLOX's yolox_nano.pth; Copyright (c) 2021-2022 Megvii Inc.",
        "⚠ The base weights were trained on COCO 2017. The fine-tune added Open Images V7 (images under CC BY 2.0), \
         UC3M-LP (CC BY 4.0), a Romanian license plate dataset (MIT), our own X5 footage, whose boxes were judged by \
         eye among candidates from several detectors, the earlier YOLOv9-t one (trained with GPL-3.0 code) \
         included, and street photos of a Vietnamese plate dataset on Hugging Face \
         (hoanglvuit/Vietnam_License_Plate_Segment_Datasets) that states no license, so its terms are unknown. \
         Details: crates/track/models/README. Check the datasets' terms before any commercial use.",
        include_str!("../../track/models/LICENSE-yolox"),
    ),
    Model(
        "PP-HumanSeg v1 (mobile)",
        "person segmentation for Freeze Trail and Echo Trail (effects)",
        "Apache-2.0",
        "PaddleSeg via the OpenCV model zoo, human_segmentation_pphumanseg_2023mar; Copyright (c) 2021 PaddlePaddle \
         Authors",
        "Trained on a \"Baidu self-built dataset\", as PaddleHub's humanseg_mobile page names it.",
        include_str!("../../effects/models/LICENSE-pphumanseg"),
    ),
    Model(
        "EfficientViT-seg B1 (ADE20K)",
        "sky segmentation for New Sky (effects)",
        "Apache-2.0",
        "MIT HAN Lab, mit-han-lab/efficientvit, efficientvit_seg_b1_ade20k; Copyright 2023 Han Cai",
        "⚠ Trained on ADE20K, whose images MIT CSAIL lets researchers use only for non-commercial research and \
         educational purposes (its annotations BSD-3-Clause), from a backbone pre-trained on ImageNet (non-commercial \
         research and education); the weights are published under Apache-2.0 by their authors. Check the datasets' \
         terms before any commercial use.",
        include_str!("../../effects/models/LICENSE-efficientvit"),
    ),
    Model(
        "TinyCLIP ViT-39M/16 Text-19M",
        "library search: pictures and words (track)",
        "MIT",
        "Microsoft's TinyCLIP (wkcn/TinyCLIP-ViT-39M-16-Text-19M-YFCC15M) as ONNX (onnx-community), its two towers \
         with the weights stored as int8 and float16; Copyright (c) Microsoft Corporation",
        "⚠ Trained on YFCC-15M (Flickr photos under Creative Commons licenses, some of them non-commercial), distilled \
         from and started with OpenCLIP ViT-B/16, which was trained on LAION-2B (web images whose rights stay with \
         their owners). The weights are published under MIT. Check the datasets' terms before any commercial use.",
        include_str!("../../track/models/LICENSE-tinyclip"),
    ),
    Model(
        "CLIP vocabulary",
        "library search: the text model's tokenizer (track)",
        "MIT",
        "OpenAI CLIP's bpe_simple_vocab_16e6.txt, its first 48,894 merges; Copyright (c) 2021 OpenAI",
        "A byte-pair table, not a trained model.",
        include_str!("../../track/models/LICENSE-clip"),
    ),
    Model(
        "RNNoise 0.2",
        "voice denoise (media)",
        "BSD-3-Clause",
        "Xiph.Org rnnoise model data; Copyright (c) 2007-2017, 2024 Jean-Marc Valin, (c) 2023 Amazon, (c) 2017 \
         Mozilla, (c) 2005-2017 Xiph.Org Foundation, (c) 2003-2004 Mark Borgerding",
        "Trained on public datasets (RNNoise's datasets.txt).",
        include_str!("../../media/models/LICENSE-rnnoise"),
    ),
    Model(
        "vo-aacenc tables",
        "AAC Huffman codebooks of the AAC encoder (media)",
        "Apache-2.0",
        "VisualOn's AAC encoder (mstorsjo/vo-aacenc); Copyright 2003-2010 VisualOn",
        "Code tables, not a trained model.",
        include_str!("../../media/src/aacenc/NOTICE-vo-aacenc"),
    ),
];

/// Name, what it sets, version, source and copyright; licence text.
const FONTS: [(&str, &str, &str, &str); 2] = [
    (
        "Inter",
        "the interface's text",
        "4.001 (release 4.1), rsms/inter; Copyright (c) 2016 The Inter Project Authors",
        include_str!("../fonts/LICENSE-inter"),
    ),
    (
        "JetBrains Mono",
        "timecodes, numbers and paths",
        "2.304, JetBrains/JetBrainsMono; Copyright 2020 The JetBrains Mono Project Authors",
        include_str!("../fonts/LICENSE-jetbrains-mono"),
    ),
];

pub struct Help {
    pub page: Page,
    /// the shared device and its driver
    gpu: String,
    os: String,
}

impl Help {
    pub fn new(g: &video::Gpu, page: Option<Page>) -> Help {
        let i = g.adapter.get_info();
        #[cfg(not(target_os = "macos"))]
        let rel = |f: &str, k: &str| {
            let s = std::fs::read_to_string(f).unwrap_or_default();
            let v = s
                .lines()
                .find_map(|l| l.strip_prefix(k))
                .map(|v| v.trim_matches('"').to_owned());
            v.unwrap_or_else(|| s.trim().to_owned())
        };
        Help {
            page: page.unwrap_or(Page::Keys),
            gpu: format!("{}, {}", i.name, crate::settings::driver(&i)),
            #[cfg(not(target_os = "macos"))]
            os: format!(
                "{}, Linux {}",
                rel("/etc/os-release", "PRETTY_NAME="),
                rel("/proc/sys/kernel/osrelease", "")
            ),
            // the version is the <string> after the ProductVersion key
            #[cfg(target_os = "macos")]
            os: format!(
                "macOS {}",
                std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist")
                    .ok()
                    .and_then(|s| {
                        let v = s.split("<key>ProductVersion</key>").nth(1)?;
                        Some(v.split("<string>").nth(1)?.split('<').next()?.to_owned())
                    })
                    .unwrap_or_default()
            ),
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("help pages")
            .resizable(false)
            .exact_size(170.0)
            .show(ui, |ui| {
                ui.add_space(6.0);
                for (p, t, _) in PAGES {
                    ui.selectable_value(&mut self.page, p, t);
                }
            });
        egui::CentralPanel::default_margins().show(ui, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink(false)
                .show(ui, |ui| {
                    ui.set_max_width(760.0);
                    ui.heading(PAGES.iter().find(|p| p.0 == self.page).map_or("", |p| p.1));
                    ui.add_space(8.0);
                    match self.page {
                        Page::Keys => self.keys(ui),
                        Page::About => self.about(ui),
                        p => {
                            for t in guide(p) {
                                ui.label(*t);
                                ui.add_space(6.0);
                            }
                        }
                    }
                });
        });
    }

    fn keys(&self, ui: &mut egui::Ui) {
        egui::Grid::new("help keys")
            .num_columns(3)
            .striped(true)
            .spacing([24.0, 6.0])
            .show(ui, |ui| {
                let mut last = "";
                for (w, k, d) in KEYS {
                    ui.label(if w == last { "" } else { w });
                    last = w;
                    ui.monospace(k);
                    ui.label(d);
                    ui.end_row();
                }
            });
        ui.add_space(8.0);
        ui.label("The editor's keys act while no text field has the focus.");
    }

    fn about(&self, ui: &mut egui::Ui) {
        let weak = ui.visuals().weak_text_color();
        egui::Grid::new("help about")
            .num_columns(2)
            .spacing([24.0, 6.0])
            .show(ui, |ui| {
                for (k, v) in [
                    (
                        "x5desk",
                        format!(
                            "{}, license {}",
                            env!("CARGO_PKG_VERSION"),
                            env!("CARGO_PKG_LICENSE")
                        ),
                    ),
                    ("Built with", env!("X5_RUSTC").into()),
                    ("Libraries", env!("X5_DEPS").into()),
                    ("Graphics", self.gpu.clone()),
                    ("System", self.os.clone()),
                ] {
                    ui.label(k);
                    ui.add(egui::Label::new(v).wrap());
                    ui.end_row();
                }
            });
        ui.add_space(8.0);
        ui.label(
            "A desktop app for the Insta360 X5, independent of Insta360. It talks to the camera with the camera's own \
             messages and uses no Insta360 software, models or online service; lens calibration comes from each \
             file.",
        );
        ui.add_space(12.0);
        ui.heading("Bundled models and tables");
        ui.add_space(4.0);
        for m in &MODELS {
            ui.horizontal_wrapped(|ui| {
                ui.strong(m.0);
                ui.label(format!("· {} · {}", m.1, m.2));
            });
            ui.colored_label(weak, m.3);
            match m.4 {
                "" => {}
                n if n.starts_with('⚠') => drop(ui.colored_label(crate::theme::SECOND, n)),
                n => drop(ui.label(n)),
            }
            ui.collapsing(format!("{} license text", m.0), |ui| {
                ui.add(egui::Label::new(egui::RichText::new(m.5).monospace().size(11.0)).wrap());
            });
            ui.add_space(6.0);
        }
        ui.label(
            "Person re-identification (track) uses no model: LOMO, a hand-made appearance feature from Liao et al., \
             \"Person Re-identification by Local Maximal Occurrence Representation and Metric Learning\" (CVPR 2015, \
             arXiv:1406.4216), written for this app from the paper, with no weights and no training data. It replaces \
             OSNet-AIN, whose training data (MSMT17) is for research use only.",
        );
        ui.add_space(12.0);
        ui.heading("Bundled fonts");
        ui.add_space(4.0);
        for f in &FONTS {
            ui.horizontal_wrapped(|ui| {
                ui.strong(f.0);
                ui.label(format!("· {} · SIL Open Font License 1.1", f.1));
            });
            ui.colored_label(weak, f.2);
            ui.collapsing(format!("{} license text", f.0), |ui| {
                ui.add(egui::Label::new(egui::RichText::new(f.3).monospace().size(11.0)).wrap());
            });
            ui.add_space(6.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages() {
        assert_eq!(Page::parse("about"), Some(Page::About));
        assert_eq!(Page::parse("Keyboard and mouse"), Some(Page::Keys));
        assert_eq!(Page::parse("nope"), None);
        // every screen has a guide, every model its licence text
        for (p, ..) in PAGES {
            assert!(
                matches!(p, Page::Keys | Page::About) || !guide(p).is_empty(),
                "{p:?}"
            );
        }
        for m in &MODELS {
            assert!(
                m.5.len() > 900 && (m.5.contains("Copyright") || m.5.contains("License")),
                "{}",
                m.0
            );
        }
        for f in &FONTS {
            assert!(f.3.contains("SIL OPEN FONT LICENSE Version 1.1"), "{}", f.0);
        }
        assert!(env!("X5_DEPS").contains("eframe 0.37"));
    }

    /// The shortcuts name the modifier egui's `command` is on this system, the keys table and the guides alike.
    #[test]
    fn modifier() {
        let (on, off) = match cfg!(target_os = "macos") {
            true => ("Cmd+", "Ctrl+"),
            false => ("Ctrl+", "Cmd+"),
        };
        assert!(
            KEYS.iter()
                .any(|k| k.1 == format!("{on}Z") && k.2 == "Undo")
        );
        let guides = PAGES.iter().flat_map(|p| guide(p.0));
        for t in KEYS.iter().map(|k| k.1).chain(guides.copied()) {
            assert!(!t.contains(off), "{t}");
        }
        assert!(
            guide(Page::Library)
                .iter()
                .any(|t| t.contains(&format!("{on}click")))
        );
    }

    /// The text people read is US English: the string literals of the app's source and the README hold no British
    /// spelling. Left out: comments, tests, the agents' engine (`export::agent`: the MCP server's field names), a
    /// settings key and a log line.
    #[test]
    fn us_spelling() {
        const UK: [&str; 36] = [
            "colour",
            "stabilis",
            "licence",
            "centre",
            "grey",
            "analysed",
            "analysing",
            "analyse ",
            "favourite",
            "metre",
            "minimis",
            "maximis",
            "recognis",
            "behaviour",
            "neighbour",
            "organis",
            "normalis",
            "optimis",
            "visualis",
            "customis",
            "synchronis",
            "initialis",
            "catalogue",
            "dialogue",
            "artefact",
            "travell",
            "anonymis",
            "monetis",
            "whilst",
            "honour",
            "flavour",
            "harbour",
            "aluminium",
            "anticlockwise",
            "judgement",
            "programme",
        ];
        const NOT: [&str; 2] = [
            "colour",
            "x5desk: not maximised in 3 s; going on at {:.0} × {:.0}",
        ];
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let (mut bad, mut dirs) = (vec![], vec![root.join("src")]);
        while let Some(d) = dirs.pop() {
            for f in std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().path()) {
                let n = f.file_name().unwrap().to_string_lossy();
                if n.contains("tests") || n.starts_with("agent") {
                    continue;
                }
                if f.is_dir() {
                    dirs.push(f);
                    continue;
                }
                if f.extension().is_none_or(|x| x != "rs") {
                    continue;
                }
                let s = std::fs::read_to_string(&f).unwrap();
                // a test module, last
                let s = s.split("\n#[cfg(test)]\n").next().unwrap();
                for l in lits(s).into_iter().filter(|l| !NOT.contains(l)) {
                    let low = l.to_lowercase();
                    bad.extend(
                        UK.iter()
                            .filter(|w| low.contains(*w))
                            .map(|w| format!("{}: {w}: {l}", f.display())),
                    );
                }
            }
        }
        let rd = std::fs::read_to_string(root.join("../../README.md"))
            .unwrap()
            .to_lowercase();
        bad.extend(
            UK.iter()
                .filter(|w| rd.contains(*w))
                .map(|w| format!("README.md: {w}")),
        );
        assert!(bad.is_empty(), "{bad:#?}");
        // the reader: comments out, raw and escaped strings whole, char literals and lifetimes skipped
        let s = r###"a("x\"y") // "c"
'"' 'b: &'b str /* "d" */ r#"e"f"# '\'' b"g""###;
        assert_eq!(lits(s), [r#"x\"y"#, "e\"f", "g"]);
    }

    /// The string literals of Rust source `s`, comments left out.
    fn lits(s: &str) -> Vec<&str> {
        let (b, mut i, mut v) = (s.as_bytes(), 0, vec![]);
        while i < b.len() {
            let id = i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
            let h = b[i + 1..].iter().take_while(|&&c| c == b'#').count();
            match b[i] {
                b'/' if b.get(i + 1) == Some(&b'/') => {
                    i += s[i..].find('\n').unwrap_or(s.len() - i)
                }
                b'/' if b.get(i + 1) == Some(&b'*') => i += s[i..].find("*/").unwrap() + 2,
                b'r' if !id && b.get(i + 1 + h) == Some(&b'"') => {
                    let (a, end) = (i + 2 + h, format!("\"{}", "#".repeat(h)));
                    let e = a + s[a..].find(&end).unwrap();
                    v.push(&s[a..e]);
                    i = e + end.len();
                }
                b'"' => {
                    let mut j = i + 1;
                    while b[j] != b'"' {
                        j += 1 + (b[j] == b'\\') as usize;
                    }
                    v.push(&s[i + 1..j]);
                    i = j + 1;
                }
                b'\'' if b.get(i + 1) == Some(&b'\\') => {
                    i += 3 + s[i + 3..].find('\'').unwrap() + 1
                }
                b'\'' => {
                    let c = s[i + 1..].chars().next().map_or(1, char::len_utf8);
                    i += if s[i + 1 + c..].starts_with('\'') {
                        2 + c
                    } else {
                        1
                    };
                }
                _ => i += 1,
            }
        }
        v
    }

    /// The driver as wgpu reports it; Metal reports none, and no separator dangles then.
    #[test]
    fn driver() {
        let i = |d: &str, v: &str, b| wgpu::AdapterInfo {
            name: "GPU".into(),
            driver: d.into(),
            driver_info: v.into(),
            ..wgpu::AdapterInfo::new(wgpu::DeviceType::IntegratedGpu, b)
        };
        let d = crate::settings::driver;
        assert_eq!(
            d(&i("radv", "Mesa 25.1.0", wgpu::Backend::Vulkan)),
            "radv Mesa 25.1.0"
        );
        assert_eq!(d(&i("radv", "", wgpu::Backend::Vulkan)), "radv");
        assert_eq!(d(&i("", "", wgpu::Backend::Metal)), "Metal");
    }
}
