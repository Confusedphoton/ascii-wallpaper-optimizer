/*
 * SPDX-FileCopyrightText: 2026 korvexx <korvexx.dev@proton.me>
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */

pragma ComponentBehavior: Bound

import QtCore
import QtQuick
import "RenderSettings.js" as RenderSettings
import "Profiles.js" as Profiles
import QtQuick.Controls as Controls
import QtQuick.Dialogs
import QtQuick.Layouts
import QtQuick.Window
import org.kde.kirigami as Kirigami

Item {
    id: root

    implicitWidth: mainLayout.implicitWidth
    implicitHeight: mainLayout.implicitHeight

    property var configDialog
    property var wallpaperConfiguration
    signal configurationChanged()

    Settings {
        id: editorState
        location: StandardPaths.writableLocation(StandardPaths.ConfigLocation)
            + "/ascii-wallpaper-optimizer/editor.ini"
        category: "WallpaperEditor"
        property int lastProfile: -1
        property string lastProfileId: ""
    }

    property string cfg_Mode: "Image"
    property string cfg_ModeB: "Image"
    property list<string> cfg_ImagesB: []
    property bool cfg_ProfileSettingsInitialized: false
    property bool cfg_ScheduleEnabled: false
    property string cfg_ManualProfile: "A"
    property string cfg_ProfileAStart: "07:00"
    property string cfg_ProfileBStart: "19:00"
    property string cfg_Profiles: ""
    property int cfg_MaxCachedRenders: 20
    property int cfg_CacheBudgetGiB: 10
    readonly property bool videoRangeValid: editMode !== "Video"
        || ((!activeSettings.VideoEndMs || activeSettings.VideoEndMs > activeSettings.VideoStartMs)
            && (!sourceCheck.info.duration_ms || activeSettings.VideoStartMs < sourceCheck.info.duration_ms))
    readonly property bool sourceReady: sourceCheck.status === "valid" && videoRangeValid
    readonly property var profiles: Profiles.decode(cfg_Profiles)
    property int editProfile: 0
    readonly property string editMode: activeSettings.Mode || "Image"
    readonly property bool showTransitionControls: editMode === "Slideshow"
        || (editMode === "Video" && activeSettings.VideoTransitionFrames > 0)
    readonly property bool showSlideshowTiming: editMode === "Slideshow"
        || (editMode === "Archive" && (sourceCheck.status === "valid" ? !sourceCheck.info.video
            : renderer.displayMatchesRequest() && !renderer.displayManifest.video))
    readonly property var editImages: activeSettings.Images || []
    readonly property bool renderBusy: renderer.renderState === "connecting" || renderer.renderState === "queued"
        || renderer.renderState === "running"
    readonly property bool previewIsCurrent: !renderer.settingsPending && !renderBusy && renderer.renderState !== "error"
    readonly property int videoPreviewMilliseconds: 3000
    readonly property var editingProfile: profiles[editProfile] || ({id: "A", name: "Profile A", startTime: "07:00"})
    property string profileMessage: ""
    property string cfg_FontFamily: "Monospace"
    property string cfg_RenderDirectory: ""
    property string cfg_RenderedState: ""
    property int cfg_FrameStride: 1
    property int cfg_VideoTransitionFrames: 0
    property int cfg_TransitionFrames: 16
    property int cfg_TransitionDuration: 1500
    property string cfg_TransitionType: "glyph-path"
    property string cfg_TransitionPace: "ease-in-out"
    property string cfg_TransitionField: "blue-noise"
    property real cfg_TransitionSpread: 0.65
    property int cfg_BackgroundMode: 0
    property string cfg_BackgroundColor: "#202028"
    property bool cfg_PerceptualLoss: true
    property string cfg_RenderStyle: "headroom"
    property string cfg_FontFamilyB: "Monospace"
    property string cfg_RenderDirectoryB: ""
    property string cfg_RenderedStateB: ""
    property int cfg_FrameStrideB: 1
    property int cfg_VideoTransitionFramesB: 0
    property int cfg_TransitionFramesB: 16
    property int cfg_TransitionDurationB: 1500
    property string cfg_TransitionTypeB: "glyph-path"
    property string cfg_TransitionPaceB: "ease-in-out"
    property string cfg_TransitionFieldB: "blue-noise"
    property real cfg_TransitionSpreadB: 0.65
    property int cfg_BackgroundModeB: 0
    property string cfg_BackgroundColorB: "#202028"
    property bool cfg_PerceptualLossB: true
    property string cfg_RenderStyleB: "headroom"
    readonly property string standardChars: Profiles.standardChars
    readonly property string flowChars: Profiles.flowChars
    property list<string> cfg_AsciiChars: Profiles.defaults.AsciiChars
    property list<string> cfg_Images: []
    property var monoFonts: [cfg_FontFamily]
    property var fontFamiliesToCheck: []
    property var foundMonoFonts: []
    property int fontScanIndex: 0
    property bool fontScanStarted: false
    property bool controlsReady: false

    function colorHex(color) {
        return "#" + [color.r, color.g, color.b].map(channel =>
            Math.round(channel * 255).toString(16).padStart(2, "0")).join("")
    }

    function applyStyleCharacters(style) {
        if (Profiles.isDefaultCharSet(activeSettings.AsciiChars))
            setProfileSetting("AsciiChars", Array.from(Profiles.defaultCharsForStyle(style)))
    }

    property int cfg_Detail: 1
    property int cfg_DetailB: 1
    readonly property var detailValues: [4, 3, 0, 1, 2]
    property bool cfg_Grayscale: false
    property int cfg_SlideInterval: 10
    property real cfg_Dither: 0.005
    property real cfg_GradientLossStrength: 1.5
    property real cfg_GlyphLuminanceBonus: 0.12
    property real cfg_GlyphEntropyStrength: 0.01
    property real cfg_FlowStrength: 0.4
    property real cfg_FlowEddies: 0.65
    property real cfg_FlowScale: 6.0
    property bool cfg_FlowAnimated: false
    property int cfg_FlowLoopSeconds: 10
    property int cfg_FlowFps: 12
    property bool cfg_InvertInk: false
    property list<string> cfg_AsciiCharsB: Profiles.defaults.AsciiChars
    property bool cfg_GrayscaleB: false
    property int cfg_SlideIntervalB: 10
    property real cfg_DitherB: 0.005
    property real cfg_GradientLossStrengthB: 1.5
    property real cfg_GlyphLuminanceBonusB: 0.12
    property real cfg_GlyphEntropyStrengthB: 0.01
    property real cfg_FlowStrengthB: 0.4
    property real cfg_FlowEddiesB: 0.65
    property real cfg_FlowScaleB: 6.0
    property bool cfg_FlowAnimatedB: false
    property int cfg_FlowLoopSecondsB: 10
    property int cfg_FlowFpsB: 12
    property bool cfg_InvertInkB: false
    property var activeSettings: Profiles.normalizedSettings({})
    property string glyphEditorMessage: ""

    property string cfg_Image: ""

    ListModel { id: imageList; objectName: "imageList" }
    property int _activePicker: -1
    property bool _isInternalUpdate: false

    function legacyConfig() {
        const config = {}
        for (const key of Object.keys(root)) {
            if (key.startsWith("cfg_") && !key.endsWith("Changed")) config[key.slice(4)] = root[key]
        }
        return config
    }

    function makeProfileSettings() {
        const profile = profiles[editProfile]
        if (profile) return Object.assign({}, profile.settings)
        return Profiles.fromLegacy(legacyConfig())[editProfile === 1 ? 1 : 0].settings
    }

    function storeProfiles(next) {
        cfg_Profiles = JSON.stringify(next)
        // Retain compatibility with existing A/B configuration entries.
        for (const profile of next) {
            if (profile.id !== "A" && profile.id !== "B") continue
            const suffix = profile.id === "B" ? "B" : ""
            for (const name of Object.keys(Profiles.defaults)) {
                const propertyName = "cfg_" + name + suffix
                if (root[propertyName] !== undefined)
                    root[propertyName] = name === "RenderStyle" && profile.settings[name] === "classic"
                        ? "headroom" : profile.settings[name]
            }
            root["cfg_PerceptualLoss" + suffix] = profile.settings.RenderStyle !== "classic"
            root["cfg_Profile" + profile.id + "Start"] = profile.startTime
        }
        activeSettings = makeProfileSettings()
        root.configurationChanged()
    }

    function setProfileSetting(name, value) {
        updateProfileSettings({[name]: value})
    }

    function updateProfileSettings(changes) {
        const next = profiles.slice()
        if (!next[editProfile]) return
        const previous = next[editProfile].settings
        const settings = Object.assign({}, previous, changes)
        if (changes.Images !== undefined)
            settings.Sources = Object.assign({}, previous.Sources, {[settings.Mode]: changes.Images})
        next[editProfile] = Object.assign({}, next[editProfile], {settings: settings})
        storeProfiles(next)
    }

    function addProfile() {
        const next = profiles.slice()
        let number = next.length + 1
        while (next.some(profile => profile.name === "Profile " + number)) number++
        next.push({id: "profile-" + Date.now().toString(16) + "-" + Math.random().toString(16).slice(2, 8),
            name: "Profile " + number, startTime: Profiles.availableStart(next),
            settings: Profiles.normalizedSettings({})})
        storeProfiles(next)
        editProfile = next.length - 1
    }

    function removeProfile() {
        if (profiles.length <= 1) return
        const removed = editingProfile.id
        const next = profiles.filter(profile => profile.id !== removed)
        if (cfg_ManualProfile === removed) cfg_ManualProfile = next[0].id
        storeProfiles(next)
        editProfile = Math.min(editProfile, next.length - 1)
        activeSettings = makeProfileSettings()
        loadFromConfig()
        rememberProfile()
    }

    function setProfileDetails(name, value) {
        const next = profiles.slice()
        if (name === "name") {
            value = value.trim()
            if (!value) return false
        }
        if (name === "startTime" && (Profiles.minute(value) < 0
                || next.some((profile, index) => index !== editProfile && profile.startTime === value))) {
            profileMessage = "Use a unique start time in HH:MM format."
            return false
        }
        next[editProfile] = Object.assign({}, next[editProfile], {[name]: value})
        storeProfiles(next)
        profileMessage = ""
        return true
    }

    function rememberProfile() {
        editorState.lastProfile = editProfile
        editorState.lastProfileId = profiles[editProfile].id
        editorState.sync()
    }

    function restoreCharacterDefaults() {
        setProfileSetting("AsciiChars", Array.from(Profiles.defaultCharsForStyle(activeSettings.RenderStyle)))
        glyphEditorMessage = ""
    }

    function setCharacters(value) {
        const glyphs = Array.from(value)
        if (glyphs.length < 1 || glyphs.length > 256) {
            glyphEditorMessage = "Enter between 1 and 256 characters."
            return false
        }
        if (new Set(glyphs).size !== glyphs.length) {
            glyphEditorMessage = "Each character must be unique (including spaces)."
            return false
        }
        if (/[\r\n\t]/.test(value)) {
            glyphEditorMessage = "Use printable characters and spaces."
            return false
        }
        setProfileSetting("AsciiChars", glyphs)
        glyphEditorMessage = ""
        return true
    }

    // Plasma calls this before copying cfg_ properties on Apply/OK.
    function saveConfig() {
        const name = profileNameField.text
        const startTime = profileStartField.text
        const characters = characterField.text
        const cacheInput = maxCachedRendersSpin.contentItem as TextInput
        const maximum = cacheInput ? maxCachedRendersSpin.valueFromText(cacheInput.text, maxCachedRendersSpin.locale)
            : cfg_MaxCachedRenders
        if (!root.setProfileDetails("name", name)) profileNameField.text = profiles[editProfile].name
        if (cfg_ScheduleEnabled && !root.setProfileDetails("startTime", startTime))
            profileStartField.text = profiles[editProfile].startTime
        if (Number.isFinite(maximum)) cfg_MaxCachedRenders = Math.max(1, Math.min(1000, maximum))
        if (!root.setCharacters(characters))
            characterField.text = Array.from(activeSettings.AsciiChars || []).join("")
        syncToConfig()
        const budgetInput = cacheBudgetSpin.contentItem as TextInput
        if (budgetInput) {
            const budget = cacheBudgetSpin.valueFromText(budgetInput.text, cacheBudgetSpin.locale)
            if (Number.isFinite(budget)) cfg_CacheBudgetGiB = Math.max(1, Math.min(1000, budget))
        }
        cacheClient.setMaximum()
        Qt.callLater(function() {
            if (sourceCheck.status === "error" || !videoRangeValid || !renderer.requestSettings.images.length) return
            if (!renderer.displayDirectory || renderer.displayShortPreview || !renderer.displayMatchesRequest()
                    || renderer.renderState === "error")
                renderer.start(false)
        })
    }

    function initializeProfileSettings() {
        if (!profiles.length) {
            storeProfiles(Profiles.fromLegacy(legacyConfig()))
            cfg_Image = ""
        }
        cfg_ProfileSettingsInitialized = true
    }

    onCfg_ProfilesChanged: {
        if (!controlsReady) return
        const profile = profiles[editProfile]
        if (!profile) return
        activeSettings = makeProfileSettings()
        if (!profileNameField.activeFocus) profileNameField.text = profile.name
        if (!profileStartField.activeFocus) profileStartField.text = profile.startTime
        if (!_isInternalUpdate) loadFromConfig()
    }

    onEditProfileChanged: {
        if (!controlsReady) return
        rememberProfile()
        activeSettings = makeProfileSettings()
        profileNameField.text = profiles[editProfile].name
        profileStartField.text = profiles[editProfile].startTime
        glyphEditorMessage = ""
        profileMessage = ""
        loadFromConfig()
        previewContainer.resetPreview()
    }

    onCfg_FontFamilyChanged: {
        if (!monoFonts.includes(cfg_FontFamily))
            monoFonts = [cfg_FontFamily].concat(monoFonts)
        if (controlsReady && editProfile === 0) fontCombo.editText = cfg_FontFamily
    }
    onActiveSettingsChanged: {
        if (!controlsReady) return
        if (!monoFonts.includes(activeSettings.FontFamily))
            monoFonts = [activeSettings.FontFamily].concat(monoFonts)
        fontCombo.editText = activeSettings.FontFamily
        characterField.text = Array.from(activeSettings.AsciiChars || []).join("")
    }

    function loadFromConfig() {
        if (_isInternalUpdate) return;
        _isInternalUpdate = true;

        imageList.clear();

        let migrated = false;
        // Derived bindings can still contain the previous profile while its
        // change handler is running. Read this profile's storage directly.
        let currentImages = Array.from(activeSettings.Images || []);

        for (let i = 0; i < currentImages.length; i++) {
            const original = String(currentImages[i]).trim();
            if (original === "") continue;

            const decoded = root.cleanPath(original);
            if (decoded !== original) {
                migrated = true;
            }

            imageList.append({ "path": decoded });
        }

        if (imageList.count === 0 && activeSettings.Mode !== "Slideshow") {
            imageList.append({ "path": "" });
        }

        if (migrated) {
            root.syncToConfig();
        }

        _isInternalUpdate = false;
    }

    function syncToConfig() {
        _isInternalUpdate = true;
        const unique = new Set();

        for (let i = 0; i < imageList.count; ++i) {
            const raw = imageList.get(i).path;
            if (!raw) continue;

            const clean = cleanPath(raw);
            if (clean) {
                unique.add(clean);
            }
        }
        
        if (JSON.stringify(Array.from(unique)) !== JSON.stringify(Array.from(editImages)))
            root.setProfileSetting("Images", Array.from(unique))
        _isInternalUpdate = false;
    }

    function clearImages() {
        imageList.clear()

        if (root.editMode !== "Slideshow") {
            imageList.append({ "path": "" })
        }

        root.syncToConfig()
        previewContainer.resetPreview()
    }

    function removeImage(index) {
        if (index >= 0 && index < imageList.count) {
            imageList.remove(index);

            syncToConfig();
            previewContainer.resetPreview()
        }
    }

    function cleanPath(url) {
        const path = String(url).trim()
        // Filesystem paths can contain literal percent escapes. Decode URLs once.
        if (!path.startsWith("file://")) return path
        const stripped = path.slice(7)
        try {
            return decodeURIComponent(stripped)
        } catch (e) {
            return stripped
        }
    }

    function toFileUrl(path) {
        if (!path) return "";
        const clean = String(path).trim();
        if (clean === "") return "";
        return "file://" + clean.split("/").map(encodeURIComponent).join("/");
    }

    Component.onCompleted: Qt.callLater(function() {
        // Wait until Plasma has supplied every cfg_ property before migrations.
        root.initializeProfileSettings()
        const remembered = root.profiles.findIndex(profile => profile.id === editorState.lastProfileId)
        const manual = root.profiles.findIndex(profile => profile.id === root.cfg_ManualProfile)
        root.editProfile = remembered >= 0 ? remembered
            : editorState.lastProfile >= 0 && editorState.lastProfile < root.profiles.length
                ? editorState.lastProfile : Math.max(0, manual)
        root.activeSettings = root.makeProfileSettings()
        root.loadFromConfig()
        root.applyStyleCharacters(root.activeSettings.RenderStyle)
        fontCombo.editText = root.activeSettings.FontFamily
        renderer.restoreCachedAssets()
        root.controlsReady = true
        root.startFontScan()
    })

    function startFontScan() {
        if (fontScanStarted) return
        fontScanStarted = true
        fontFamiliesToCheck = Qt.fontFamilies()
        foundMonoFonts = []
        fontScanIndex = 0
        fontScanTimer.start()
    }

    Timer {
        id: fontScanTimer
        interval: 0
        repeat: true
        onTriggered: {
            let end = Math.min(root.fontScanIndex + 8, root.fontFamiliesToCheck.length)
            for (let i = root.fontScanIndex; i < end; ++i) {
                let family = root.fontFamiliesToCheck[i]
                fontProbe.font = Qt.font({ family: family, pointSize: 12 })
                let widthI = fontProbe.advanceWidth("i")
                if (widthI > 0 && Math.abs(widthI - fontProbe.advanceWidth("W")) < 0.01)
                    root.foundMonoFonts.push(family)
            }
            root.fontScanIndex = end
            if (end >= root.fontFamiliesToCheck.length) {
                stop()
                root.monoFonts = Array.from(new Set([root.activeSettings.FontFamily].concat(root.foundMonoFonts))).sort()
            }
        }
    }

    RenderClient {
        id: renderer
        objectName: "renderClient"
        requestSettings: RenderSettings.request(
            root.editMode === "Slideshow" ? Array.from(root.editImages) : Array.from(root.editImages).slice(0, 1), root.activeSettings)
        cachedDirectory: root.activeSettings.RenderDirectory
        cachedState: root.activeSettings.RenderedState
        playbackSettings: ({mode: root.editMode, slideInterval: root.activeSettings.SlideInterval,
            transitionDuration: root.activeSettings.TransitionDuration})
        onAssetsReady: {
            cacheClient.refresh()
            if (!root.controlsReady || displayShortPreview || !displayMatchesRequest()) return
            if (root.activeSettings.RenderDirectory !== displayDirectory)
                root.setProfileSetting("RenderDirectory", displayDirectory)
            if (root.activeSettings.RenderedState !== publishedState)
                root.setProfileSetting("RenderedState", publishedState)
        }
    }

    SourceCheck {
        id: sourceCheck
        objectName: "sourceCheck"
        enabled: root.controlsReady
        serviceUrl: renderer.serviceUrl
        inputFormat: renderer.requestSettings.input_format
        paths: renderer.requestSettings.images || []
    }

    CacheClient {
        id: cacheClient
        objectName: "cacheClient"
        maximum: root.cfg_MaxCachedRenders
        gib: root.cfg_CacheBudgetGiB
        serviceUrl: renderer.serviceUrl
        Component.onCompleted: Qt.callLater(refresh)
    }

    FontMetrics {
        id: fontProbe
    }

    FileDialog {
        id: imagePicker
        objectName: "sourcePicker"
        title: root.editMode === "Video" ? "Select Video"
            : root.editMode === "Archive" ? "Select Prepared ASCII Archive" : "Select Wallpaper"

        currentFolder: StandardPaths.standardLocations(StandardPaths.PicturesLocation)[0]
        fileMode: root.editMode === "Slideshow" ? FileDialog.OpenFiles : FileDialog.OpenFile
        nameFilters: root.editMode === "Video"
            ? ["Video files (*.mp4 *.mkv *.webm *.avi *.mov *.m4v *.mpeg *.mpg *.gif)", "All files (*)"]
            : root.editMode === "Archive"
                ? ["Compressed ASCII archives (*.zip)", "All files (*)"]
                : ["Image files (*.png *.jpg *.jpeg)"]

        onAccepted: {
            if (fileMode === FileDialog.OpenFiles) {
                for (const file of selectedFiles) {
                    const clean = root.cleanPath(file.toString());

                    if (!clean) continue;

                    let exists = false;
                    for (let i = 0; i < imageList.count; ++i) {
                        if (root.cleanPath(imageList.get(i).path) === clean) {
                            exists = true;
                            break;
                        }
                    }

                    if (!exists) {
                        imageList.append({ "path": clean });
                    }
                }
            } else {
                if (root._activePicker !== -1) {
                    const clean = root.cleanPath(selectedFile.toString());

                    if (root._activePicker === 0 && imageList.count > 1) {
                        imageList.remove(1, imageList.count - 1)
                    }

                    let duplicate = false
                    for (let i = 0; i < imageList.count; ++i) {
                        if (i === root._activePicker) continue
                        if (root.cleanPath(imageList.get(i).path) === clean) {
                            duplicate = true; break
                        }
                    }

                    if (!duplicate) {
                        imageList.setProperty(root._activePicker, "path", clean)
                    }
                }

                root._activePicker = -1
            }

            root.syncToConfig();
            previewContainer.resetPreview()
        }
        onRejected: {
            root._activePicker = -1;
        }
    }

    ColorDialog {
        id: backgroundPicker
        title: "Select background color"
        selectedColor: root.activeSettings.BackgroundColor
        onAccepted: {
            root.setProfileSetting("BackgroundColor", root.colorHex(selectedColor))
        }
    }
    
    ColumnLayout {
        id: mainLayout
        width: parent.width
        spacing: Kirigami.Units.largeSpacing

        // --- Preview Card ---
        Kirigami.ShadowedRectangle {
            id: previewCard

            Layout.alignment: Qt.AlignHCenter
            Layout.fillWidth: true
            Layout.maximumWidth: Kirigami.Units.gridUnit * 25
            
            implicitHeight: width * renderer.physicalHeight / Math.max(1, renderer.physicalWidth)

            Kirigami.Theme.colorSet: Kirigami.Theme.View
            Kirigami.Theme.inherit: false

            color: Kirigami.Theme.backgroundColor
            
            border.color: Qt.rgba(Kirigami.Theme.textColor.r, Kirigami.Theme.textColor.g, Kirigami.Theme.textColor.b, 0.15)
            border.width: 1
            
            radius: Kirigami.Units.largeSpacing

            shadow.size: 4
            shadow.yOffset: 2
            shadow.color: Qt.rgba(0, 0, 0, 0.1)

            Item {
                id: previewContainer

                anchors.fill: parent
                anchors.margins: Kirigami.Units.smallSpacing

                clip: true

                property bool actualPixels: false
                property point panOffset: Qt.point(0, 0)

                onActualPixelsChanged: panOffset = Qt.point(0, 0)
                function resetPreview() {
                    previewPlayback.reset()
                }

                PlaybackController {
                    id: previewPlayback
                    objectName: "previewPlayback"
                    ready: previewShader.ready && previewShader.displayGeneration === renderer.displayGeneration
                    loading: previewShader.loading
                    slideshowEnabled: renderer.displayPlaybackSettings.mode === "Slideshow"
                        || (renderer.displayPlaybackSettings.mode === "Archive"
                            && renderer.displayManifest.image_count > 1)
                    manifest: renderer.displayManifest
                    enabled: previewShader.visible
                    imageCount: renderer.displayImageCount
                    frameCount: renderer.displayFrameCount
                    generation: renderer.displayGeneration
                    slideInterval: (renderer.displayPlaybackSettings.slideInterval || 10) * 1000
                    transitionDuration: renderer.displayPlaybackSettings.transitionDuration || 1500
                }

                AsciiShader {
                    id: previewShader
                    objectName: "previewShader"
                    anchors.centerIn: parent
                    anchors.horizontalCenterOffset: previewContainer.panOffset.x
                    anchors.verticalCenterOffset: previewContainer.panOffset.y
                    readonly property var nativeSize: renderer.displayManifest.output_size
                        || [renderer.physicalWidth, renderer.physicalHeight]
                    width: previewContainer.actualPixels ? nativeSize[0] / Screen.devicePixelRatio : parent.width
                    height: previewContainer.actualPixels ? nativeSize[1] / Screen.devicePixelRatio : parent.height
                    // Compose at display resolution before shrinking the glyphs.
                    // Sampling the maps directly at thumbnail size aliases their
                    // coverage and changes the apparent brightness and colors.
                    outputTextureSize: previewContainer.actualPixels ? Qt.size(nativeSize[0], nativeSize[1])
                        : Qt.size(renderer.physicalWidth, renderer.physicalHeight)
                    smoothOutput: !previewContainer.actualPixels
                    mipmapOutput: !previewContainer.actualPixels

                    renderDirectory: renderer.displayDirectory
                    visible: !!renderDirectory
                    generation: renderer.displayGeneration
                    manifest: renderer.displayManifest
                    imageCount: renderer.displayImageCount
                    currentIndex: previewPlayback.currentIndex
                    nextIndex: previewPlayback.nextIndex
                    transitionProgress: previewPlayback.transitionProgress
                    transitionFrame: previewPlayback.transitionFrame
                    transitionFrames: renderer.displayFrameCount
                    loopFrame: previewPlayback.loopFrame
                }

                DragHandler {
                    target: null
                    enabled: previewContainer.actualPixels
                    property point dragStart: Qt.point(0, 0)
                    onActiveChanged: if (active) dragStart = previewContainer.panOffset
                    onActiveTranslationChanged: {
                        if (!active) return
                        const x = Math.max(0, (previewShader.width - previewContainer.width) / 2)
                        const y = Math.max(0, (previewShader.height - previewContainer.height) / 2)
                        previewContainer.panOffset = Qt.point(
                            Math.max(-x, Math.min(x, dragStart.x + activeTranslation.x)),
                            Math.max(-y, Math.min(y, dragStart.y + activeTranslation.y)))
                    }
                }

                Controls.Label {
                    anchors.centerIn: parent
                    text: previewShader.frameError || (!root.editImages.length ? "Choose a source to preview"
                        : root.renderBusy ? "Rendering…" : "Preview your changes here")
                    visible: !previewShader.ready
                }

                Rectangle {
                    anchors.right: parent.right
                    anchors.bottom: parent.bottom
                    anchors.margins: Kirigami.Units.smallSpacing

                    width: previewText.width + (Kirigami.Units.smallSpacing * 2)
                    height: previewText.height + Kirigami.Units.smallSpacing
                    radius: 4
                    visible: previewShader.ready
                    color: Qt.rgba(0, 0, 0, 0.6)

                    Controls.Label {
                        id: previewText
                        objectName: "previewLabel"
                        anchors.centerIn: parent
                        text: !root.previewIsCurrent || previewShader.displayGeneration !== renderer.displayGeneration
                            ? "Last render"
                            : renderer.displayShortPreview ? "Video excerpt" : "Preview"
                        font.pointSize: 8
                        color: "white"
                        font.weight: Font.Bold
                    }
                }
            }
        }

        ColumnLayout {
            Layout.alignment: Qt.AlignHCenter
            Layout.fillWidth: true
            Layout.maximumWidth: Kirigami.Units.gridUnit * 25
            spacing: Kirigami.Units.smallSpacing

            Controls.ProgressBar {
                Layout.fillWidth: true
                from: 0
                to: 1
                value: renderer.progress
                indeterminate: renderer.renderState === "connecting" || (renderer.renderState === "running" && renderer.progress === 0)
                visible: root.renderBusy
            }

            Controls.Label {
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                visible: text.length > 0
                text: sourceCheck.status === "error" ? sourceCheck.message
                    : !root.videoRangeValid ? qsTr("Choose a clip end after the start and a start within the video.")
                    : root.renderBusy ? (renderer.renderState === "running" && renderer.renderStartedAt
                        && renderer.progress > 0.05 && renderer.progress < 1
                        ? qsTr("%1 · about %2 min left").arg(renderer.stage)
                            .arg(((Date.now() - renderer.renderStartedAt) * (1 - renderer.progress)
                                / renderer.progress / 60000).toLocaleString(Qt.locale(), "f", 1))
                        : renderer.stage)
                    : renderer.stage === "Render cancelled" ? qsTr("Render cancelled.")
                    : renderer.renderState === "error" ? renderer.error
                    : sourceCheck.status === "checking" ? "Checking source…"
                    : renderer.displayShortPreview && root.previewIsCurrent ? "Apply to render the full video."
                    : ""
            }

            RowLayout {
                Layout.alignment: Qt.AlignRight

                Controls.Button {
                    objectName: "previewZoom"
                    text: qsTr("Actual pixels")
                    checkable: true
                    checked: previewContainer.actualPixels
                    visible: previewShader.ready
                    onToggled: previewContainer.actualPixels = checked
                    Controls.ToolTip.text: qsTr("Show each rendered pixel at display size. Drag to pan.")
                    Controls.ToolTip.visible: hovered
                }

                Controls.Button {
                    objectName: "cancelRenderButton"
                    text: qsTr("Cancel")
                    visible: root.renderBusy
                    enabled: !!renderer.jobGeneration && !renderer.cancelling && renderer.renderState !== "connecting"
                    onClicked: renderer.cancelRender()
                }

                Controls.Button {
                    objectName: "previewChangesButton"
                    text: "Preview changes"
                    enabled: root.sourceReady && !root.renderBusy
                    onClicked: {
                        if (root.editMode === "Video" && root.previewIsCurrent && renderer.displayDirectory
                                && !renderer.displayShortPreview) {
                            previewContainer.resetPreview()
                        } else {
                            renderer.start(false, root.editMode === "Video" ? root.videoPreviewMilliseconds : 0)
                        }
                    }
                }

                Controls.Button {
                    text: "Rebuild"
                    flat: true
                    enabled: root.sourceReady && !root.renderBusy
                    Controls.ToolTip.visible: hovered
                    Controls.ToolTip.text: root.editMode === "Video" ? "Re-render the entire video" : "Render again and refresh cached assets"
                    onClicked: renderer.start(true)
                }

                Controls.Button {
                    text: "Check source again"
                    flat: true
                    visible: sourceCheck.status === "error"
                    onClicked: sourceCheck.inspect()
                }
            }
        }

        // --- Options ---
        Kirigami.FormLayout {
            Layout.fillWidth: true

            Kirigami.Separator {
                Kirigami.FormData.isSection: true
                Kirigami.FormData.label: "Profile Mode"
            }

            RowLayout {
                Kirigami.FormData.label: "Editing Profile:"
                Layout.fillWidth: true
                Controls.ComboBox {
                    objectName: "editingProfileCombo"
                    Layout.fillWidth: true
                    model: root.profiles.map(profile => profile.name)
                    currentIndex: root.editProfile
                    onActivated: index => root.editProfile = index
                }
                Controls.Button { text: "Add"; onClicked: root.addProfile() }
                Controls.Button { text: "Remove"; enabled: root.profiles.length > 1; onClicked: root.removeProfile() }
            }

            Controls.TextField {
                id: profileNameField
                objectName: "profileNameField"
                Kirigami.FormData.label: "Profile Name:"
                Layout.fillWidth: true
                text: root.editingProfile.name
                onEditingFinished: if (!root.setProfileDetails("name", text)) text = root.editingProfile.name
            }

            Controls.Switch {
                Kirigami.FormData.label: "Time of Day:"
                text: "Switch profiles automatically"
                checked: root.cfg_ScheduleEnabled
                onToggled: {
                    root.cfg_ScheduleEnabled = checked
                    root.configurationChanged()
                }
            }

            Controls.ComboBox {
                objectName: "manualProfileCombo"
                Kirigami.FormData.label: "Active Profile:"
                Layout.fillWidth: true
                visible: !root.cfg_ScheduleEnabled
                model: root.profiles.map(profile => profile.name)
                currentIndex: Math.max(0, root.profiles.findIndex(profile => profile.id === root.cfg_ManualProfile))
                onActivated: index => {
                    root.cfg_ManualProfile = root.profiles[index].id
                    root.configurationChanged()
                }
            }

            Controls.TextField {
                id: profileStartField
                objectName: "profileStartField"
                Kirigami.FormData.label: "Starts At:"
                visible: root.cfg_ScheduleEnabled
                text: root.editingProfile.startTime
                inputMask: "99:99"
                onEditingFinished: if (!root.setProfileDetails("startTime", text)) text = root.editingProfile.startTime
            }

            Controls.Label {
                visible: root.cfg_ScheduleEnabled
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: root.profileMessage || "Each profile stays active from its start time until the next profile starts, including across midnight."
            }

            Kirigami.Separator {
                Kirigami.FormData.isSection: true
                Kirigami.FormData.label: "Source"
            }

            Controls.ComboBox {
                id: modeCombo
                objectName: "modeCombo"
                Kirigami.FormData.label: "Source Type:"
                Layout.fillWidth: true

                model: Profiles.sourceModes
                currentIndex: model.indexOf(root.editMode)

                onActivated: index => root.setProfileSetting("Mode", model[index])
            }

            ColumnLayout {
                Kirigami.FormData.isSection: true

                Layout.fillWidth: true
                spacing: Kirigami.Units.smallSpacing

                Controls.ScrollView {
                    id: imageScrollView

                    Layout.fillWidth: true

                    Layout.preferredHeight: Math.min(imageListColumn.implicitHeight, Kirigami.Units.gridUnit * 13)
                    Layout.maximumHeight: Kirigami.Units.gridUnit * 13

                    clip: true
                    Controls.ScrollBar.horizontal.policy: Controls.ScrollBar.AlwaysOff
                    Controls.ScrollBar.vertical.policy: Controls.ScrollBar.AsNeeded

                    ColumnLayout {
                        id: imageListColumn
                        width: imageScrollView.availableWidth
                        spacing: Kirigami.Units.smallSpacing

                        Repeater {
                            model: imageList

                            delegate: RowLayout {
                                id: imageRow
                                required property int index
                                required property string path
                                Layout.fillWidth: true
                                visible: root.editMode === "Slideshow" || imageRow.index === 0

                                ColumnLayout {
                                    spacing: -5

                                    Layout.preferredHeight: Kirigami.Units.gridUnit * 2
                                    Layout.preferredWidth: Kirigami.Units.gridUnit * 1.5

                                    Controls.ToolButton {
                                        icon.name: "arrow-up"
                                        visible: root.editMode === "Slideshow"
                                        enabled: visible && imageRow.index > 0

                                        Layout.fillWidth: true
                                        Layout.fillHeight: true

                                        onClicked: {
                                            imageList.move(imageRow.index, imageRow.index - 1, 1);

                                            root.syncToConfig();
                                            previewContainer.resetPreview();
                                        }
                                    }

                                    Controls.ToolButton {
                                        icon.name: "arrow-down"
                                        visible: root.editMode === "Slideshow"
                                        enabled: visible && imageRow.index < imageList.count - 1

                                        Layout.fillWidth: true
                                        Layout.fillHeight: true

                                        onClicked: {
                                            imageList.move(imageRow.index, imageRow.index + 1, 1);

                                            root.syncToConfig();
                                            previewContainer.resetPreview();
                                        }
                                    }
                                }

                                Controls.TextField {
                                    text: root.cleanPath(imageRow.path)
                                    placeholderText: root.editMode === "Video" ? "Select a video…"
                                        : root.editMode === "Archive" ? "Select a prepared archive…" : "Select an image…"
                                    readOnly: true
                                    Layout.fillWidth: true
                                }

                                Controls.Button {
                                    icon.name: "document-open"
                                    text: root.editMode === "Video" ? "Select Video"
                                        : root.editMode === "Archive" ? "Select Archive" : "Select Image"

                                    visible: root.editMode !== "Slideshow"
                                    enabled: root.editMode !== "Slideshow"

                                    onClicked: {
                                        root._activePicker = imageRow.index;

                                        imagePicker.fileMode = FileDialog.OpenFile;
                                        imagePicker.open();
                                    }
                                }

                                Controls.Button {
                                    icon.name: "list-remove"

                                    enabled: imageList.count > 1
                                    visible: root.editMode === "Slideshow" ? true : false

                                    onClicked: {
                                        root.removeImage(imageRow.index)
                                    }
                                }
                            }
                        }
                    }
                }

                RowLayout {
                    Layout.fillWidth: true

                    visible: root.editMode === "Slideshow"

                    Controls.Button {
                        Kirigami.FormData.label: ""

                        Layout.fillWidth: true
                        Layout.preferredWidth: 0

                        enabled: root.editMode === "Slideshow"
                        
                        text: "Select Images"
                        icon.name: "list-add"
                        
                        onClicked: {
                            imagePicker.fileMode = FileDialog.OpenFiles;
                            imagePicker.open();
                        }
                    }

                    Controls.Button {
                        Kirigami.FormData.label: ""

                        Layout.fillWidth: true
                        Layout.preferredWidth: 0

                        enabled: root.editMode === "Slideshow"
                        
                        text: "Clear Images"
                        icon.name: "edit-delete"
                        
                        onClicked: {
                            root.clearImages();
                        }
                    }
                }
            }

            Controls.Label {
                objectName: "archiveSourceHint"
                visible: root.editMode === "Archive"
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: "Import a prepared compressed ASCII archive. Appearance comes from the archive; video archives keep their recorded frame timing."
            }

            Kirigami.Separator {
                visible: root.editMode === "Video"
                Kirigami.FormData.isSection: true
                Kirigami.FormData.label: "Video"
            }

            RowLayout {
                visible: root.editMode === "Video"
                Kirigami.FormData.label: qsTr("Clip range:")
                Layout.fillWidth: true

                ClipTimeSpinBox {
                    objectName: "clipStart"
                    Accessible.name: qsTr("Clip start")
                    value: Math.round(root.activeSettings.VideoStartMs / 100)
                    onValueModified: root.setProfileSetting("VideoStartMs", value * 100)
                }

                Controls.Label { text: qsTr("to") }

                ClipTimeSpinBox {
                    objectName: "clipEnd"
                    Accessible.name: qsTr("Clip end")
                    autoEnd: true
                    value: Math.round(root.activeSettings.VideoEndMs / 100)
                    onValueModified: root.setProfileSetting("VideoEndMs", value * 100)
                }

                Controls.Label { text: qsTr("seconds") }
            }

            Controls.SpinBox {
                objectName: "frameStrideSpin"
                visible: root.editMode === "Video"
                Kirigami.FormData.label: "Frame Subsampling:"
                from: 1
                to: 10000
                editable: true
                value: root.activeSettings.FrameStride
                onValueModified: root.setProfileSetting("FrameStride", value)
                Controls.ToolTip.text: "Render every Nth source frame. One renders every frame. Playback keeps the video's original duration."
                Controls.ToolTip.visible: hovered
            }

            Controls.SpinBox {
                objectName: "videoTransitionFramesSpin"
                visible: root.editMode === "Video"
                Kirigami.FormData.label: "Interpolated Frames:"
                from: 0
                to: 118
                editable: true
                value: root.activeSettings.VideoTransitionFrames
                onValueModified: root.setProfileSetting("VideoTransitionFrames", value)
                Controls.ToolTip.text: "Insert this many transition frames between sampled source frames. Zero disables interpolation."
                Controls.ToolTip.visible: hovered
            }

            Controls.Label {
                objectName: "videoWorkEstimate"
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                visible: root.editMode === "Video" && root.sourceReady
                text: {
                    const duration = sourceCheck.info.duration_ms
                    const start = root.activeSettings.VideoStartMs
                    const end = Math.min(duration, root.activeSettings.VideoEndMs || duration)
                    const frames = sourceCheck.info.source_frames
                    if (!duration || !frames)
                        return qsTr("Frame count and size are available once the renderer reads the timeline.")
                    const count = Math.max(1, Math.ceil(frames * (end - start) / duration
                        / root.activeSettings.FrameStride))
                    const prepared = count + Math.max(0, count - 1) * root.activeSettings.VideoTransitionFrames
                    const seconds = ((end - start) / 1000).toLocaleString(Qt.locale(), "f", 1)
                    const columns = [180, 120, 80, 240, 320][root.activeSettings.Detail]
                    const width = Math.max(1, renderer.physicalWidth)
                    const cell = Math.max(2, Math.min(127, Math.round(width / columns)))
                    const cells = Math.ceil(width / cell) * Math.ceil(renderer.physicalHeight / (2 * cell))
                    const block = 4096
                    const frameBytes = (Math.ceil(3 * cells / block) * 2 + 1) * block
                    const storage = (prepared * frameBytes / (1024 * 1024)).toLocaleString(Qt.locale(), "f", 1)
                    const estimate = qsTr("About %1 source frames → %2 frames over %3 s. Allow roughly %4 MiB on disk.")
                        .arg(count).arg(prepared).arg(seconds).arg(storage)
                    const last = renderer.displaySettings
                    const timing = renderer.displayManifest.video?.solve_seconds_per_sample
                    if (timing && last.style === renderer.requestSettings.style
                            && last.perceptual_loss === renderer.requestSettings.perceptual_loss
                            && last.detail === renderer.requestSettings.detail
                            && last.chars === renderer.requestSettings.chars
                            && JSON.stringify(last.size) === JSON.stringify([renderer.physicalWidth, renderer.physicalHeight]))
                        return estimate + " " + qsTr("Estimated solve time %1 min.")
                            .arg((count * timing / 60).toLocaleString(Qt.locale(), "f", 1))
                    return estimate + " " + qsTr("Render a preview to estimate solve time.")
                }
            }

            Controls.Label {
                visible: root.editMode === "Video"
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: qsTr("Preview renders up to three seconds from the clip start. Playback loops without audio.")
            }

            Kirigami.Separator {
                visible: root.editMode !== "Archive"
                Kirigami.FormData.isSection: true
                Kirigami.FormData.label: "Style"
            }

            Controls.ComboBox {
                visible: root.editMode !== "Archive"
                objectName: "renderStyleCombo"
                Kirigami.FormData.label: "Render Style:"
                Layout.fillWidth: true
                model: ["Perceptual headroom", "Classic headroom", "Stroke graph", "Flow domains"]
                currentIndex: ["headroom", "classic", "stroke", "flow"].indexOf(root.activeSettings.RenderStyle)
                onActivated: index => {
                    const style = ["headroom", "classic", "stroke", "flow"][index]
                    root.setProfileSetting("RenderStyle", style)
                    if (style === "flow" && root.activeSettings.GlyphEntropyStrength === 0.01)
                        root.setProfileSetting("GlyphEntropyStrength", 0.02)
                    root.applyStyleCharacters(style)
                }
            }

            StyleSample {
                visible: root.editMode !== "Archive"
                Layout.fillWidth: true
                style: root.activeSettings.RenderStyle
            }

            Controls.CheckBox {
                visible: root.editMode !== "Archive"
                id: invertInkCheck
                Kirigami.FormData.label: "Ink Polarity:"
                text: "Dark ink on a light canvas"
                checked: root.activeSettings.InvertInk
                onToggled: if (root.controlsReady) root.setProfileSetting("InvertInk", checked)
            }

            Controls.CheckBox {
                visible: root.editMode !== "Archive"
                id: grayscaleCheck
                Kirigami.FormData.label: "Grayscale:"
                checked: root.activeSettings.Grayscale
                onToggled: if (root.controlsReady) root.setProfileSetting("Grayscale", checked)
            }

            Kirigami.Separator {
                visible: root.editMode !== "Archive"
                Kirigami.FormData.isSection: true
                Kirigami.FormData.label: "Appearance"
            }

            Controls.ComboBox {
                objectName: "cropMode"
                visible: root.editMode !== "Archive"
                Kirigami.FormData.label: qsTr("Framing:")
                Layout.fillWidth: true
                model: [qsTr("Fill screen"), qsTr("Fit entire source")]
                currentIndex: root.activeSettings.Crop === "fit" ? 1 : 0
                onActivated: index => root.setProfileSetting("Crop", index === 1 ? "fit" : "fill")
            }

            CropEditor {
                visible: root.editMode !== "Archive" && root.activeSettings.Crop === "fill"
                    && root.editImages.length > 0
                Layout.fillWidth: true
                source: root.editMode === "Video" ? "" : root.toFileUrl(root.editImages[0])
                outputAspect: renderer.physicalWidth / Math.max(1, renderer.physicalHeight)
                focusX: root.activeSettings.FocusX
                focusY: root.activeSettings.FocusY
                onFocusPicked: (x, y) => root.updateProfileSettings({FocusX: x, FocusY: y})
            }

            Controls.ComboBox {
                visible: root.editMode !== "Archive"
                id: fontCombo
                Layout.fillWidth: true
                editable: true

                Kirigami.FormData.label: "Font Family:"

                model: Array.from(new Set([root.activeSettings.FontFamily].concat(root.monoFonts)))
                currentIndex: find(root.activeSettings.FontFamily)
                onDownChanged: if (down) root.startFontScan()

                onActivated: {
                    root.setProfileSetting("FontFamily", currentText)
                }

                onAccepted: {
                    root.setProfileSetting("FontFamily", editText)
                }
            }

            ColumnLayout {
                visible: root.editMode !== "Archive"
                Kirigami.FormData.label: "Characters:"
                Layout.fillWidth: true

                Controls.TextField {
                    id: characterField
                    objectName: "characterField"
                    Layout.fillWidth: true
                    text: Array.from(root.activeSettings.AsciiChars || []).join("")
                    font.family: root.activeSettings.FontFamily
                    selectByMouse: true
                    Accessible.name: "ASCII characters"
                    onTextEdited: root.setCharacters(text)
                    onEditingFinished: {
                        if (!root.setCharacters(text))
                            text = Array.from(root.activeSettings.AsciiChars || []).join("")
                    }
                }

                RowLayout {
                    Layout.fillWidth: true
                    Controls.Label {
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        text: "One copy of each character. Spaces count as characters."
                    }
                    Controls.Button {
                        text: "Restore defaults"
                        onClicked: root.restoreCharacterDefaults()
                    }
                }

                Controls.Label {
                    Layout.fillWidth: true
                    visible: root.glyphEditorMessage.length > 0
                    text: root.glyphEditorMessage
                    wrapMode: Text.WordWrap
                }
            }

            RowLayout {
                visible: root.editMode !== "Archive"
                Kirigami.FormData.label: "Detail Level:"

                Controls.ComboBox {
                    id: detailPreset
                    Layout.fillWidth: true
                    model: ["Ultra high (~320 columns)", "Very high (~240 columns)",
                        "High (~180 columns)", "Mid (~120 columns)", "Low (~80 columns)"]
                    currentIndex: root.detailValues.indexOf(root.activeSettings.Detail)
                    onActivated: index => {
                        root.setProfileSetting("Detail", root.detailValues[index])
                    }
                }

                Controls.Label {
                    Layout.preferredWidth: Kirigami.Units.gridUnit * 10
                    text: {
                        const columns = [180, 120, 80, 240, 320][root.activeSettings.Detail];
                        const physicalWidth = Math.round(Screen.width * Screen.devicePixelRatio);
                        const physicalHeight = Math.round(Screen.height * Screen.devicePixelRatio);
                        const cellWidth = Math.min(127, Math.max(2, Math.round(physicalWidth / columns)));
                        const rows = Math.ceil(physicalHeight / (cellWidth * 2));
                        const actualColumns = Math.ceil(physicalWidth / cellWidth);
                        return actualColumns + "×" + rows;
                    }
                    font.weight: Font.Bold
                }
            }

            RowLayout {
                Kirigami.FormData.label: "Dithering Strength:"
                visible: root.editMode !== "Archive" && (root.activeSettings.RenderStyle === "classic")

                Controls.Slider {
                    id: ditherSlider
                    objectName: "ditherSlider"
                    Layout.fillWidth: true
                    from: 0
                    to: 0.05
                    stepSize: 0.001
                    value: root.activeSettings.Dither
                    onMoved: root.setProfileSetting("Dither", value)
                }
                Controls.Label {
                    Layout.preferredWidth: Kirigami.Units.gridUnit * 10
                    text: ditherSlider.value.toFixed(3)
                }
            }

            RowLayout {
                Kirigami.FormData.label: "Sobel Edge Loss:"
                visible: root.editMode !== "Archive" && (root.activeSettings.RenderStyle !== "stroke")

                Controls.Slider {
                    id: gradientLossSlider
                    objectName: "gradientLossSlider"
                    Layout.fillWidth: true
                    from: 0
                    to: 4
                    stepSize: 0.1
                    value: root.activeSettings.GradientLossStrength
                    onMoved: root.setProfileSetting("GradientLossStrength", value)
                }
                Controls.Label {
                    Layout.preferredWidth: Kirigami.Units.gridUnit * 10
                    text: gradientLossSlider.value.toFixed(1)
                }
            }

            RowLayout {
                Kirigami.FormData.label: "Glyph Luminosity Bonus:"
                visible: root.editMode !== "Archive" && (root.activeSettings.RenderStyle !== "stroke")

                Controls.Slider {
                    id: glyphLuminanceBonusSlider
                    objectName: "glyphLuminanceBonusSlider"
                    Layout.fillWidth: true
                    from: 0
                    to: 0.5
                    stepSize: 0.0025
                    value: root.activeSettings.GlyphLuminanceBonus
                    onMoved: root.setProfileSetting("GlyphLuminanceBonus", value)
                }
                Controls.Label {
                    Layout.preferredWidth: Kirigami.Units.gridUnit * 10
                    text: glyphLuminanceBonusSlider.value.toFixed(4)
                }
            }

            RowLayout {
                Kirigami.FormData.label: "Glyph Variety:"
                visible: root.editMode !== "Archive" && (root.activeSettings.RenderStyle !== "stroke")

                Controls.Slider {
                    id: glyphEntropySlider
                    objectName: "glyphEntropySlider"
                    Layout.fillWidth: true
                    from: 0
                    to: 0.1
                    stepSize: 0.001
                    value: root.activeSettings.GlyphEntropyStrength
                    onMoved: root.setProfileSetting("GlyphEntropyStrength", value)
                    Controls.ToolTip.text: "Higher values reduce repeated glyphs. Zero disables this; the default is "
                        + (root.activeSettings.RenderStyle === "flow" ? "0.020." : "0.010.")
                    Controls.ToolTip.visible: hovered
                }
                Controls.Label {
                    Layout.preferredWidth: Kirigami.Units.gridUnit * 10
                    text: glyphEntropySlider.value.toFixed(3)
                }
            }

            RowLayout {
                Kirigami.FormData.label: "Flow Influence:"
                visible: root.editMode !== "Archive" && (root.activeSettings.RenderStyle === "flow")
                Controls.Slider {
                    id: flowStrengthSlider
                    objectName: "flowStrengthSlider"
                    Layout.fillWidth: true
                    from: 0; to: 2; stepSize: 0.05
                    value: root.activeSettings.FlowStrength
                    onMoved: root.setProfileSetting("FlowStrength", value)
                    Controls.ToolTip.text: "How strongly glyph shapes follow the simulated flow."
                    Controls.ToolTip.visible: hovered
                }
                Controls.Label {
                    Layout.preferredWidth: Kirigami.Units.gridUnit * 10
                    text: flowStrengthSlider.value.toFixed(2)
                }
            }

            RowLayout {
                Kirigami.FormData.label: "Eddy Strength:"
                visible: root.editMode !== "Archive" && (root.activeSettings.RenderStyle === "flow")
                Controls.Slider {
                    id: flowEddiesSlider
                    objectName: "flowEddiesSlider"
                    Layout.fillWidth: true
                    from: 0; to: 2; stepSize: 0.05
                    value: root.activeSettings.FlowEddies
                    onMoved: root.setProfileSetting("FlowEddies", value)
                }
                Controls.Label {
                    Layout.preferredWidth: Kirigami.Units.gridUnit * 10
                    text: flowEddiesSlider.value.toFixed(2)
                }
            }

            RowLayout {
                Kirigami.FormData.label: "Domain Size:"
                visible: root.editMode !== "Archive" && (root.activeSettings.RenderStyle === "flow")
                Controls.Slider {
                    id: flowScaleSlider
                    objectName: "flowScaleSlider"
                    Layout.fillWidth: true
                    from: 1; to: 24; stepSize: 0.5
                    value: root.activeSettings.FlowScale
                    onMoved: root.setProfileSetting("FlowScale", value)
                    Controls.ToolTip.text: "Spatial scale of streams and eddies, in character widths."
                    Controls.ToolTip.visible: hovered
                }
                Controls.Label {
                    Layout.preferredWidth: Kirigami.Units.gridUnit * 10
                    text: flowScaleSlider.value.toFixed(1)
                }
            }

            Controls.CheckBox {
                objectName: "flowAnimatedCheck"
                visible: root.editMode !== "Archive" && root.editMode !== "Video" && (root.activeSettings.RenderStyle === "flow")
                Kirigami.FormData.label: "Flow Playback:"
                text: "Animate flow"
                checked: root.activeSettings.FlowAnimated
                onToggled: root.setProfileSetting("FlowAnimated", checked)
            }
            RowLayout {
                visible: root.editMode !== "Archive" && root.editMode !== "Video" && (root.activeSettings.RenderStyle === "flow" && root.activeSettings.FlowAnimated)
                Kirigami.FormData.label: "Loop Length:"
                Controls.SpinBox {
                    objectName: "flowLoopSecondsSpin"
                    from: 1; to: 30
                    value: root.activeSettings.FlowLoopSeconds
                    onValueModified: root.setProfileSetting("FlowLoopSeconds", value)
                }
                Controls.Label { text: "seconds" }
            }
            RowLayout {
                visible: root.editMode !== "Archive" && root.editMode !== "Video" && (root.activeSettings.RenderStyle === "flow" && root.activeSettings.FlowAnimated)
                Kirigami.FormData.label: "Animation Frames:"
                Controls.SpinBox {
                    objectName: "flowFpsSpin"
                    from: 4; to: 24
                    value: root.activeSettings.FlowFps
                    onValueModified: root.setProfileSetting("FlowFps", value)
                }
                Controls.Label { text: "per second" }
            }
            Controls.Label {
                visible: root.editMode !== "Archive" && root.editMode !== "Video" && (root.activeSettings.RenderStyle === "flow" && root.activeSettings.FlowAnimated)
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: "Longer loops and more frames take longer to render. Slides change at the end of a complete loop."
            }

            RowLayout {
                visible: root.editMode !== "Archive"
                Kirigami.FormData.label: "Background:"

                Controls.ComboBox {
                    Layout.fillWidth: true
                    model: ["Image darks (uniform)", "Choose a color"]
                    currentIndex: root.activeSettings.BackgroundMode
                    onActivated: index => {
                        root.setProfileSetting("BackgroundMode", index)
                    }
                }
                Rectangle {
                    visible: root.activeSettings.BackgroundMode === 1
                    Layout.preferredWidth: 24
                    Layout.preferredHeight: 24
                    radius: 3
                    color: root.activeSettings.BackgroundColor
                    border.color: Kirigami.Theme.textColor
                }
                Controls.Button {
                    visible: root.activeSettings.BackgroundMode === 1
                    text: root.activeSettings.BackgroundColor
                    onClicked: backgroundPicker.open()
                }
            }

            Kirigami.Separator {
                Kirigami.FormData.isSection: true
                Kirigami.FormData.label: root.editMode === "Archive" ? "Playback" : "Transition"
                visible: root.showTransitionControls || root.showSlideshowTiming
            }

            Controls.ComboBox {
                objectName: "transitionType"
                Kirigami.FormData.label: "Transition Type:"
                visible: root.showTransitionControls
                Layout.fillWidth: true
                model: ["Glyph paths", "Earth mover"]
                currentIndex: ["glyph-path", "earth-mover"].indexOf(root.activeSettings.TransitionType)
                onActivated: index => root.setProfileSetting("TransitionType", ["glyph-path", "earth-mover"][index])
            }

            Controls.SpinBox {
                Kirigami.FormData.label: "Transition Frames:"
                visible: root.editMode === "Slideshow"
                from: 2
                to: 120
                value: root.activeSettings.TransitionFrames
                onValueModified: root.setProfileSetting("TransitionFrames", value)
            }

            Controls.SpinBox {
                Kirigami.FormData.label: "Transition Time (ms):"
                visible: root.showSlideshowTiming
                from: 100
                to: 30000
                stepSize: 100
                value: root.activeSettings.TransitionDuration
                onValueModified: root.setProfileSetting("TransitionDuration", value)
            }

            Controls.ComboBox {
                Kirigami.FormData.label: "Transition Pacing:"
                visible: root.showTransitionControls
                Layout.fillWidth: true
                model: ["Linear", "Ease in", "Ease out", "Ease in and out"]
                currentIndex: ["linear", "ease-in", "ease-out", "ease-in-out"].indexOf(root.activeSettings.TransitionPace)
                onActivated: index => root.setProfileSetting("TransitionPace", ["linear", "ease-in", "ease-out", "ease-in-out"][index])
            }

            Controls.ComboBox {
                Kirigami.FormData.label: "Morph Pattern:"
                visible: root.showTransitionControls
                Layout.fillWidth: true
                model: ["Blue noise dissolve", "Ripple", "Spiral", "Directional flow", "From edges", "Image salience"]
                currentIndex: ["blue-noise", "ripple", "spiral", "directional", "edge", "salience"].indexOf(root.activeSettings.TransitionField)
                onActivated: index => root.setProfileSetting("TransitionField", ["blue-noise", "ripple", "spiral", "directional", "edge", "salience"][index])
            }

            RowLayout {
                Kirigami.FormData.label: "Spatial Stagger:"
                visible: root.showTransitionControls
                Controls.Slider {
                    id: staggerSlider
                    Layout.fillWidth: true
                    from: 0
                    to: 0.9
                    stepSize: 0.05
                    value: root.activeSettings.TransitionSpread
                    onMoved: root.setProfileSetting("TransitionSpread", value)
                }
                Controls.Label { text: staggerSlider.value.toFixed(2) }
            }

            RowLayout {
                Kirigami.FormData.label: "Slide Interval:"
                visible: root.showSlideshowTiming

                Controls.Slider {
                    id: intervalSlider
                    Layout.fillWidth: true
                    snapMode: Controls.Slider.SnapOnRelease
                    stepSize: 2.5
                    from: 5
                    to: 30
                    value: root.activeSettings.SlideInterval
                    onValueChanged: previewContainer.resetPreview()
                    onMoved: root.setProfileSetting("SlideInterval", value)
                }
                Controls.Label {
                    Layout.preferredWidth: Kirigami.Units.gridUnit * 7
                    text: intervalSlider.value + " seconds"
                    font.weight: Font.Bold
                }
            }

            Kirigami.Separator {
                Kirigami.FormData.isSection: true
                Kirigami.FormData.label: "Render Cache"
            }

            Controls.SpinBox {
                id: maxCachedRendersSpin
                objectName: "maxCachedRendersSpin"
                Kirigami.FormData.label: "Maximum Cached Renders:"
                from: 1
                to: 1000
                editable: true
                value: root.cfg_MaxCachedRenders
                onValueModified: {
                    root.cfg_MaxCachedRenders = value
                    root.configurationChanged()
                }
            }

            Controls.SpinBox {
                id: cacheBudgetSpin
                objectName: "cacheBudgetSpin"
                Kirigami.FormData.label: qsTr("Disk budget (GiB):")
                from: 1
                to: 1000
                editable: true
                value: root.cfg_CacheBudgetGiB
                onValueModified: {
                    root.cfg_CacheBudgetGiB = value
                    root.configurationChanged()
                }
            }

            Controls.Button {
                objectName: "clearCacheButton"
                Kirigami.FormData.label: ""
                text: "Clear Cache"
                icon.name: "edit-clear"
                enabled: !cacheClient.busy
                onClicked: cacheClient.clear()
            }

            Controls.Label {
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                text: cacheClient.message || (cacheClient.bytes < 0
                    ? qsTr("In-use renders stay available until replaced.")
                    : qsTr("%1 GiB used. In-use renders can exceed the budget.")
                        .arg((cacheClient.bytes / (1024 * 1024 * 1024)).toLocaleString(Qt.locale(), "f", 2)))
            }
        }
    }
}
