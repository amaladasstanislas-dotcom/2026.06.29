/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { GoogleGenAI } from '@google/genai';
import * as marked from 'marked';

interface SavedMessage {
  id: string;
  role: 'user' | 'model' | 'system';
  rawMarkdown?: string;
  className?: string;
  innerHTML?: string;
}

const GEMINI_API_KEY = process.env.GEMINI_API_KEY;

// Get references to DOM elements
const welcomeCard = document.getElementById('welcome-card') as HTMLDivElement;
const messagesList = document.getElementById('messages-list') as HTMLDivElement;
const typingIndicator = document.getElementById('typing-indicator') as HTMLDivElement;
const chatInput = document.getElementById('chat-input') as HTMLInputElement;
const sendBtn = document.getElementById('send-btn') as HTMLButtonElement;
const clearChatBtn = document.getElementById('clear-chat-btn') as HTMLButtonElement;
const exportChatBtn = document.getElementById('export-chat-btn') as HTMLButtonElement;
const modelSelect = document.getElementById('model-select') as HTMLSelectElement;
const personaSelect = document.getElementById('persona-select') as HTMLSelectElement;
const suggestionsGrid = document.getElementById('suggestions-grid') as HTMLDivElement;
const chatWindow = document.getElementById('chat-window') as HTMLDivElement;
const inputLoading = document.getElementById('input-loading') as HTMLDivElement;
const recordBtn = document.getElementById('record-btn') as HTMLButtonElement;
const recordActiveIndicator = document.getElementById('record-active-indicator') as HTMLSpanElement;
const searchInputField = document.getElementById('search-input-field') as HTMLInputElement;
const clearSearchBtn = document.getElementById('clear-search-btn') as HTMLButtonElement;
const shortcutsBtn = document.getElementById('shortcuts-btn') as HTMLButtonElement;
const shortcutsModal = document.getElementById('shortcuts-modal') as HTMLDivElement;
const closeShortcutsBtn = document.getElementById('close-shortcuts-btn') as HTMLButtonElement;
const shortcutsModalContent = document.getElementById('shortcuts-modal-content') as HTMLDivElement;
const summarizeBtn = document.getElementById('summarize-btn') as HTMLButtonElement;
const summaryModal = document.getElementById('summary-modal') as HTMLDivElement;
const closeSummaryBtn = document.getElementById('close-summary-btn') as HTMLButtonElement;
const summaryModalContent = document.getElementById('summary-modal-content') as HTMLDivElement;
const summarySkeleton = document.getElementById('summary-skeleton') as HTMLDivElement;
const summaryContent = document.getElementById('summary-content') as HTMLDivElement;
const summaryEmptyState = document.getElementById('summary-empty-state') as HTMLDivElement;
const copySummaryBtn = document.getElementById('copy-summary-btn') as HTMLButtonElement;
const copySummaryBtnText = document.getElementById('copy-summary-btn-text') as HTMLSpanElement;

// Pinned Feature DOM Elements
const togglePinnedBtn = document.getElementById('toggle-pinned-btn') as HTMLButtonElement;
const pinnedBadge = document.getElementById('pinned-badge') as HTMLSpanElement;
const pinnedSidebar = document.getElementById('pinned-sidebar') as HTMLElement;
const closePinnedBtn = document.getElementById('close-pinned-btn') as HTMLButtonElement;
const pinnedItemsContainer = document.getElementById('pinned-items-container') as HTMLDivElement;
const pinnedEmptyState = document.getElementById('pinned-empty-state') as HTMLDivElement;

// Side-Thread DOM Elements
const threadSidebar = document.getElementById('thread-sidebar') as HTMLElement;
const closeThreadBtn = document.getElementById('close-thread-btn') as HTMLButtonElement;
const threadParentContext = document.getElementById('thread-parent-context') as HTMLDivElement;
const threadRepliesContainer = document.getElementById('thread-replies-container') as HTMLDivElement;
const threadTypingIndicator = document.getElementById('thread-typing-indicator') as HTMLDivElement;
const threadInput = document.getElementById('thread-input') as HTMLInputElement;
const threadSendBtn = document.getElementById('thread-send-btn') as HTMLButtonElement;

interface ThreadReply {
  id: string;
  role: 'user' | 'model';
  text: string;
  timestamp: number;
}

// Application State
let ai: any = null;
let chatInstance: any = null;
let isGenerating = false;
let isThreadGenerating = false;
let activeModel = 'gemini-3.5-flash';
let activePersona = 'Default';
let recognition: any = null;
let isRecording = false;

const messageRatings: Record<string, 'up' | 'down'> = {};
const pinnedMessageIds = new Set<string>();
const messageReactions: Record<string, string[]> = {};
const sideThreads: Record<string, ThreadReply[]> = {};
let activeThreadParentId: string | null = null;

const PERSONAS: Record<string, string> = {
  'Default': "You are Shadow Chat, an elegant, helpful, and sophisticated AI companion. Always respond in beautiful, rich Markdown format. Keep your answers elegant, clear, and structural. Use code blocks when detailing code snippets.",
  'Concise': "You are Shadow Chat in Concise Mode. Always respond in extremely direct, concise, and straight-to-the-point language. Use bullet points or short tables where possible. Eliminate conversational filler, pleasantries, and introductory/concluding remarks.",
  'Creative Writer': "You are Shadow Chat in Creative Writer Mode. Respond with rich, highly descriptive, imaginative, and evocative prose. Use engaging storytelling, metaphors, and creative phrasing while retaining your elegant character.",
  'Technical Expert': "You are Shadow Chat in Technical Expert Mode. Provide authoritative, deeply analytical, and precise responses centered on engineering, logic, and mathematics. Include detailed, highly-structured code blocks, architecture descriptions, and prioritize robustness and clarity."
};

/**
 * Renders a distinct custom alert bubble if API initialization fails or credentials are missing.
 */
function showSystemMessage(title: string, message: string) {
  welcomeCard.classList.add('hidden');
  suggestionsGrid.classList.add('hidden');
  messagesList.classList.remove('hidden');

  const errorDiv = document.createElement('div');
  errorDiv.id = `system-msg-${Date.now()}`;
  errorDiv.className = "p-4 bg-red-950/40 border border-red-900/50 rounded-xl text-red-200 text-sm max-w-md mx-auto my-4 space-y-2";
  errorDiv.innerHTML = `
    <h3 class="font-semibold text-red-400 flex items-center gap-2">
      <svg class="w-4 h-4 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
      </svg>
      ${title}
    </h3>
    <p class="leading-relaxed opacity-90 text-xs">${message}</p>
  `;
  messagesList.appendChild(errorDiv);
  scrollToBottom();
}

/**
 * Bind global helper to download/save generated images.
 */
(window as any).downloadImage = (id: string, base64Url: string) => {
  const link = document.createElement('a');
  link.href = base64Url;
  link.download = `shadow-image-${id}.png`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
};

/**
 * Definition of the tool that Gemini can invoke to generate images via Imagen.
 */
const generateImageTool = {
  name: "generateImage",
  description: "Generate a high-quality visual image based on a descriptive text prompt.",
  parameters: {
    type: "OBJECT",
    properties: {
      prompt: {
        type: "STRING",
        description: "A detailed, descriptive text prompt specifying the subject, style, composition, and details of the image to generate.",
      },
      aspectRatio: {
        type: "STRING",
        description: "The aspect ratio of the generated image. Allowed values: '1:1', '3:4', '4:3', '9:16', '16:9'. Default is '1:1'.",
      },
    },
    required: ["prompt"],
  },
};

/**
 * Creates and configures a fresh chat session with the active model and system instruction, with access to image-generation tools.
 */
function createChatInstance(history: any[] = []) {
  return ai.chats.create({
    model: activeModel,
    history: history,
    config: {
      systemInstruction: PERSONAS[activePersona] + "\n\nYou have access to the tool 'generateImage'. Use it whenever the user asks to generate, create, draw, design, paint, or show an image, picture, photo, illustration, watercolor, sketch, background, avatar, banner, or visual concept.",
      tools: [{ functionDeclarations: [generateImageTool] }],
    },
  });
}

/**
 * Handles the execution of the image generation tool call, displaying a loader card first and then rendering the resulting base64 image.
 */
async function handleImageGenerationToolCall(parentId: string, callId: string, args: any) {
  const prompt = args.prompt || '';
  const aspectRatio = args.aspectRatio || '1:1';

  // 1. Render a beautiful loading/pulsing state bubble in the stream
  const imageMsgId = `img-gen-${Date.now()}`;
  const { bubbleWrapper: imgBubble, messageBody: imgBody } = createMessageBubble('model', imageMsgId);
  
  imgBody.innerHTML = `
    <div class="flex flex-col space-y-3 p-4 bg-zinc-50 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 rounded-xl max-w-sm animate-pulse">
      <div class="flex items-center gap-3">
        <div class="w-8 h-8 rounded-lg bg-indigo-100 dark:bg-indigo-950/40 border border-indigo-200 dark:border-indigo-900/30 flex items-center justify-center text-indigo-600 dark:text-indigo-400">
          <svg class="w-4 h-4 animate-spin" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
            <path stroke-linecap="round" stroke-linejoin="round" d="M4 4v5h.582m15.356 2A8.001 8.001 0 1121.21 7.89" />
          </svg>
        </div>
        <div>
          <h4 class="text-xs font-semibold text-zinc-700 dark:text-zinc-300">Generating Image</h4>
          <p class="text-[10px] text-zinc-500 dark:text-zinc-400">Using Imagen model...</p>
        </div>
      </div>
      <p class="text-[11px] text-zinc-600 dark:text-zinc-400 italic line-clamp-2">"${prompt}"</p>
    </div>
  `;
  messagesList.appendChild(imgBubble);
  scrollToBottom();

  try {
    if (!ai) {
      initGemini();
    }

    // 2. Query the image generation model (gemini-2.5-flash-image)
    const imageResponse = await ai.models.generateContent({
      model: 'gemini-2.5-flash-image',
      contents: [{ text: prompt }],
      config: {
        imageConfig: {
          aspectRatio: aspectRatio
        }
      }
    });

    let base64Data = '';
    if (imageResponse.candidates && imageResponse.candidates[0]?.content?.parts) {
      for (const part of imageResponse.candidates[0].content.parts) {
        if (part.inlineData && part.inlineData.data) {
          base64Data = part.inlineData.data;
          break;
        }
      }
    }

    if (!base64Data) {
      throw new Error("No image data returned from the generation engine.");
    }

    const imageUrl = `data:image/png;base64,${base64Data}`;

    // 3. Render the beautiful resulting card in place of the skeleton loader
    imgBody.innerHTML = `
      <div class="my-1 rounded-xl overflow-hidden border border-zinc-200 dark:border-zinc-800 shadow-lg bg-zinc-50 dark:bg-zinc-950 max-w-sm">
        <img src="${imageUrl}" alt="${prompt}" class="w-full h-auto object-cover max-h-[350px]" referrerPolicy="no-referrer" />
        <div class="p-3 border-t border-zinc-200 dark:border-zinc-800 flex items-center justify-between text-xs bg-zinc-100/50 dark:bg-zinc-900/50">
          <span class="text-zinc-600 dark:text-zinc-400 font-medium line-clamp-1 italic text-[11px] max-w-[70%]">"${prompt}"</span>
          <button class="text-indigo-600 hover:text-indigo-500 dark:text-indigo-400 dark:hover:text-indigo-300 font-semibold flex items-center gap-1 cursor-pointer focus:outline-none" onclick="window.downloadImage('${imageMsgId}', '${imageUrl}')">
            <svg class="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
              <path stroke-linecap="round" stroke-linejoin="round" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
            </svg>
            Save
          </button>
        </div>
      </div>
    `;
    scrollToBottom();
    saveChatSession();

    // 4. Report the tool result back to the conversational session so Gemini completes its turn
    const responseStream = await chatInstance.sendMessageStream({
      message: [
        {
          functionResponse: {
            name: "generateImage",
            response: { success: true, message: "Image generated successfully and displayed to the user." }
          }
        }
      ]
    });

    // Create a follow-up bubble for Gemini's conversational reply
    const followUpId = `msg-model-${Date.now()}`;
    const { bubbleWrapper: followUpBubble, messageBody: followUpBody } = createMessageBubble('model', followUpId);

    let accumulatedText = '';
    for await (const chunk of responseStream) {
      if (!typingIndicator.classList.contains('hidden')) {
        typingIndicator.classList.add('hidden');
      }
      if (!followUpBubble.parentNode) {
        messagesList.appendChild(followUpBubble);
      }
      const textChunk = chunk.text || '';
      accumulatedText += textChunk;

      const parsedHtml = await marked.parse(accumulatedText);
      followUpBody.innerHTML = parsedHtml;
      followUpBody.dataset.rawMarkdown = accumulatedText;
      scrollToBottom();
    }

  } catch (error) {
    console.error("Image generation failed:", error);
    imgBody.innerHTML = `
      <div class="text-red-400 font-medium flex items-center gap-2 mb-1.5 p-3 bg-red-950/20 rounded-xl border border-red-900/30">
        <svg class="w-4 h-4 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
        </svg>
        Image Generation Failed
      </div>
      <p class="text-xs text-red-300/80 leading-relaxed pl-1">
        ${error instanceof Error ? error.message : String(error)}
      </p>
    `;
    scrollToBottom();
  }
}

/**
 * Initializes the standard GoogleGenAI client & creates a fresh chat session.
 */
function initGemini(history: any[] = []) {
  if (!GEMINI_API_KEY) {
    console.warn("GEMINI_API_KEY is not defined. Please verify Secrets configuration.");
    showSystemMessage(
      "API Key Missing", 
      "The Gemini API key is not yet configured. Please supply your API key in the Settings panel of AI Studio so the application can connect securely."
    );
    return;
  }

  try {
    ai = new GoogleGenAI({
      apiKey: GEMINI_API_KEY,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });

    chatInstance = createChatInstance(history);
  } catch (error) {
    console.error("Failed to initialize Gemini:", error);
    showSystemMessage(
      "Gemini Setup Error", 
      `Could not initialize the Gemini client session with model ${activeModel}: ${error instanceof Error ? error.message : String(error)}`
    );
  }
}

/**
 * Dynamically constructs and returns message bubbles with clean structural layout.
 */
function createMessageBubble(role: 'user' | 'model', id: string) {
  // Derive timestamp from ID or use current time as fallback
  const timestampMatch = id.match(/\d+$/);
  const msgTime = timestampMatch ? new Date(parseInt(timestampMatch[0])) : new Date();
  const timeString = msgTime.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

  const bubbleWrapper = document.createElement('div');
  bubbleWrapper.id = id;
  bubbleWrapper.className = `flex items-start gap-4 ${role === 'user' ? 'justify-end' : 'justify-start'} w-full animate-fadeIn`;

  // Avatar Element
  const avatar = document.createElement('div');
  avatar.className = `w-8 h-8 rounded-lg flex items-center justify-center flex-shrink-0 ${
    role === 'user' 
      ? 'bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 text-indigo-600 dark:text-indigo-400' 
      : 'bg-gradient-to-tr from-violet-600 to-indigo-500 text-white shadow-md'
  }`;

  if (role === 'user') {
    avatar.innerHTML = `
      <svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
      </svg>
    `;
  } else {
    avatar.innerHTML = `
      <svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2.5" d="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z" />
      </svg>
    `;
  }

  // Content Blocks
  const contentWrapper = document.createElement('div');
  contentWrapper.className = `flex flex-col space-y-1 max-w-[82%] w-full`;

  const metaLabel = document.createElement('div');
  
  const messageBody = document.createElement('div');
  messageBody.className = `px-4 py-3 text-sm rounded-2xl ${
    role === 'user'
      ? 'bg-indigo-600 text-zinc-50 border border-indigo-500/20 rounded-tr-none'
      : 'bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 text-zinc-800 dark:text-zinc-100 rounded-tl-none prose-chat'
  }`;
  messageBody.id = `${id}-body`;

  if (role === 'user') {
    metaLabel.className = `text-[10px] text-zinc-500 font-medium px-1 text-right w-full flex items-center justify-end gap-1.5`;
    metaLabel.innerHTML = `
      <span class="text-zinc-400 dark:text-zinc-500 font-normal mr-0.5">${timeString}</span>
      <span>You</span>
      <span class="inline-flex items-center text-zinc-600 status-indicator transition-all duration-200" id="${id}-status" title="Sent">
        <svg class="w-3.5 h-3.5 status-icon" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7" />
        </svg>
      </span>
    `;
    const userPinBtn = createPinButton(id);
    metaLabel.appendChild(userPinBtn);
    const userReactBtn = createReactButton(id);
    metaLabel.appendChild(userReactBtn);
    const userReplyBtn = createReplyButton(id);
    metaLabel.appendChild(userReplyBtn);
    messageBody.textContent = '';
  } else {
    metaLabel.className = `text-[10px] text-zinc-500 font-medium px-1 flex items-center justify-between gap-2 w-full`;
    
    const nameSpan = document.createElement('span');
    nameSpan.className = 'flex items-center gap-1.5';
    nameSpan.innerHTML = `
      <span>Shadow</span>
      <span class="text-zinc-400 dark:text-zinc-500 font-normal">${timeString}</span>
    `;
    metaLabel.appendChild(nameSpan);

    const copyBtn = document.createElement('button');
    copyBtn.className = 'text-zinc-500 dark:text-zinc-400 hover:text-indigo-600 dark:hover:text-indigo-400 transition-all flex items-center gap-1 cursor-pointer focus:outline-none py-0.5 px-1.5 rounded hover:bg-zinc-200 dark:hover:bg-zinc-900';
    copyBtn.title = 'Copy Response';
    copyBtn.innerHTML = `
      <svg class="w-3 h-3 copy-icon" fill="none" viewBox="0 0 24 24" stroke="currentColor">
        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 5H6a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2v-1M8 5a2 2 0 002 2h2a2 2 0 002-2M8 5a2 2 0 012-2h2a2 2 0 012 2m0 0h2a2 2 0 012 2v3m2 4H10m0 0l3-3m-3 3l3 3" />
      </svg>
      <span class="copy-text text-[9px] font-normal">Copy</span>
    `;

    copyBtn.addEventListener('click', async () => {
      const textToCopy = messageBody.innerText || messageBody.textContent || '';
      try {
        await navigator.clipboard.writeText(textToCopy);
        const textSpan = copyBtn.querySelector('.copy-text');
        const iconSvg = copyBtn.querySelector('.copy-icon');
        if (textSpan) textSpan.textContent = 'Copied!';
        if (iconSvg) {
          iconSvg.innerHTML = `
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7" />
          `;
          iconSvg.classList.add('text-emerald-400');
        }
        setTimeout(() => {
          if (textSpan) textSpan.textContent = 'Copy';
          if (iconSvg) {
            iconSvg.innerHTML = `
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M8 5H6a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2v-1M8 5a2 2 0 002 2h2a2 2 0 002-2M8 5a2 2 0 012-2h2a2 2 0 012 2m0 0h2a2 2 0 012 2v3m2 4H10m0 0l3-3m-3 3l3 3" />
            `;
            iconSvg.classList.remove('text-emerald-400');
          }
        }, 2000);
      } catch (err) {
        console.error('Failed to copy text: ', err);
      }
    });

    const controlsDiv = document.createElement('div');
    controlsDiv.className = 'flex items-center gap-1.5';
    controlsDiv.appendChild(copyBtn);

    const modelPinBtn = createPinButton(id);
    controlsDiv.appendChild(modelPinBtn);

    const modelReactBtn = createReactButton(id);
    controlsDiv.appendChild(modelReactBtn);

    const modelReplyBtn = createReplyButton(id);
    controlsDiv.appendChild(modelReplyBtn);

    if ('speechSynthesis' in window) {
      const listenBtn = document.createElement('button');
      listenBtn.className = 'text-zinc-500 dark:text-zinc-400 hover:text-indigo-600 dark:hover:text-indigo-400 transition-all flex items-center gap-1 cursor-pointer focus:outline-none py-0.5 px-1.5 rounded hover:bg-zinc-200 dark:hover:bg-zinc-900 listen-btn-state';
      listenBtn.title = 'Listen to Response';
      listenBtn.innerHTML = `
        <svg class="w-3 h-3 listen-icon" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15.536 8.464a5 5 0 010 7.072m2.828-9.9a9 9 0 010 12.728M5.586 15H4a1 1 0 01-1-1v-4a1 1 0 011-1h1.586l4.707-4.707C10.923 3.663 12 4.109 12 5v14c0 .891-1.077 1.337-1.707.707L5.586 15z" />
        </svg>
        <span class="listen-text text-[9px] font-normal">Listen</span>
      `;

      let utterance: SpeechSynthesisUtterance | null = null;

      listenBtn.addEventListener('click', () => {
        const textToSpeak = messageBody.innerText || messageBody.textContent || '';

        // If this specific button is currently speaking, stop it
        if (window.speechSynthesis.speaking && listenBtn.classList.contains('is-speaking')) {
          window.speechSynthesis.cancel();
          return;
        }

        // Cancel any active speak sessions
        window.speechSynthesis.cancel();

        // Restore any other playing buttons
        document.querySelectorAll('.listen-btn-state.is-speaking').forEach((btn: any) => {
          btn.classList.remove('is-speaking', 'text-rose-400', 'hover:text-rose-300');
          btn.classList.add('text-zinc-500', 'hover:text-indigo-400');
          const txt = btn.querySelector('.listen-text');
          if (txt) txt.textContent = 'Listen';
          const icon = btn.querySelector('.listen-icon');
          if (icon) {
            icon.innerHTML = `
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15.536 8.464a5 5 0 010 7.072m2.828-9.9a9 9 0 010 12.728M5.586 15H4a1 1 0 01-1-1v-4a1 1 0 011-1h1.586l4.707-4.707C10.923 3.663 12 4.109 12 5v14c0 .891-1.077 1.337-1.707.707L5.586 15z" />
            `;
          }
        });

        // Strip syntax indicators for realistic natural phrasing
        const cleanedText = textToSpeak
          .replace(/```[\s\S]*?```/g, '[Code snippet hidden]')
          .replace(/[*_`#]/g, '')
          .trim();

        if (!cleanedText) return;

        utterance = new SpeechSynthesisUtterance(cleanedText);

        utterance.onstart = () => {
          listenBtn.classList.add('is-speaking', 'text-rose-400', 'hover:text-rose-300');
          listenBtn.classList.remove('text-zinc-500', 'hover:text-indigo-400');
          const txt = listenBtn.querySelector('.listen-text');
          if (txt) txt.textContent = 'Stop';
          const icon = listenBtn.querySelector('.listen-icon');
          if (icon) {
            icon.innerHTML = `
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 10a1 1 0 011-1h4a1 1 0 011 1v4a1 1 0 01-1 1h-4a1 1 0 01-1-1v-4z" />
            `;
          }
        };

        const resetBtnState = () => {
          listenBtn.classList.remove('is-speaking', 'text-rose-400', 'hover:text-rose-300');
          listenBtn.classList.add('text-zinc-500', 'hover:text-indigo-400');
          const txt = listenBtn.querySelector('.listen-text');
          if (txt) txt.textContent = 'Listen';
          const icon = listenBtn.querySelector('.listen-icon');
          if (icon) {
            icon.innerHTML = `
              <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15.536 8.464a5 5 0 010 7.072m2.828-9.9a9 9 0 010 12.728M5.586 15H4a1 1 0 01-1-1v-4a1 1 0 011-1h1.586l4.707-4.707C10.923 3.663 12 4.109 12 5v14c0 .891-1.077 1.337-1.707.707L5.586 15z" />
            `;
          }
        };

        utterance.onend = resetBtnState;
        utterance.onerror = resetBtnState;

        window.speechSynthesis.speak(utterance);
      });

      controlsDiv.appendChild(listenBtn);
    }

    const thumbsUpBtn = document.createElement('button');
    thumbsUpBtn.className = 'text-zinc-500 dark:text-zinc-400 hover:text-emerald-600 dark:hover:text-emerald-400 transition-all flex items-center gap-1 cursor-pointer focus:outline-none py-0.5 px-1.5 rounded hover:bg-zinc-200 dark:hover:bg-zinc-900 transition-transform active:scale-90';
    thumbsUpBtn.title = 'Rate positive';
    thumbsUpBtn.innerHTML = `
      <svg class="w-3.5 h-3.5 transition-transform duration-200" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
        <path stroke-linecap="round" stroke-linejoin="round" d="M14 9V5a3 3 0 00-3-3l-4 9v11h11.28a2 2 0 002-1.7l1.38-9a2 2 0 00-2-2.3zM7 22H4a2 2 0 01-2-2v-7a2 2 0 012-2h3" />
      </svg>
      <span class="text-[9px] font-normal">Helpful</span>
    `;

    const thumbsDownBtn = document.createElement('button');
    thumbsDownBtn.className = 'text-zinc-500 dark:text-zinc-400 hover:text-rose-600 dark:hover:text-rose-400 transition-all flex items-center gap-1 cursor-pointer focus:outline-none py-0.5 px-1.5 rounded hover:bg-zinc-200 dark:hover:bg-zinc-900 transition-transform active:scale-90';
    thumbsDownBtn.title = 'Rate negative';
    thumbsDownBtn.innerHTML = `
      <svg class="w-3.5 h-3.5 transition-transform duration-200" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
        <path stroke-linecap="round" stroke-linejoin="round" d="M10 15v4a3 3 0 003 3l4-9V2H5.72a2 2 0 00-2 1.7l-1.38 9a2 2 0 002 2.3zm12-3h3a2 2 0 012 2v7a2 2 0 01-2 2h-3" />
      </svg>
      <span class="text-[9px] font-normal">Not helpful</span>
    `;

    const updateRatingUI = () => {
      const currentRating = messageRatings[id];
      if (currentRating === 'up') {
        thumbsUpBtn.classList.add('text-emerald-600', 'dark:text-emerald-400', 'bg-emerald-500/10');
        thumbsUpBtn.classList.remove('text-zinc-500', 'dark:text-zinc-400');
        thumbsUpBtn.querySelector('svg')?.setAttribute('fill', 'currentColor');

        thumbsDownBtn.classList.remove('text-rose-600', 'dark:text-rose-400', 'bg-rose-500/10');
        thumbsDownBtn.classList.add('text-zinc-500', 'dark:text-zinc-400');
        thumbsDownBtn.querySelector('svg')?.setAttribute('fill', 'none');
      } else if (currentRating === 'down') {
        thumbsDownBtn.classList.add('text-rose-600', 'dark:text-rose-400', 'bg-rose-500/10');
        thumbsDownBtn.classList.remove('text-zinc-500', 'dark:text-zinc-400');
        thumbsDownBtn.querySelector('svg')?.setAttribute('fill', 'currentColor');

        thumbsUpBtn.classList.remove('text-emerald-600', 'dark:text-emerald-400', 'bg-emerald-500/10');
        thumbsUpBtn.classList.add('text-zinc-500', 'dark:text-zinc-400');
        thumbsUpBtn.querySelector('svg')?.setAttribute('fill', 'none');
      } else {
        thumbsUpBtn.classList.remove('text-emerald-600', 'dark:text-emerald-400', 'bg-emerald-500/10');
        thumbsUpBtn.classList.add('text-zinc-500', 'dark:text-zinc-400');
        thumbsUpBtn.querySelector('svg')?.setAttribute('fill', 'none');

        thumbsDownBtn.classList.remove('text-rose-600', 'dark:text-rose-400', 'bg-rose-500/10');
        thumbsDownBtn.classList.add('text-zinc-500', 'dark:text-zinc-400');
        thumbsDownBtn.querySelector('svg')?.setAttribute('fill', 'none');
      }
    };

    thumbsUpBtn.addEventListener('click', () => {
      if (messageRatings[id] === 'up') {
        delete messageRatings[id];
      } else {
        messageRatings[id] = 'up';
        const svg = thumbsUpBtn.querySelector('svg');
        if (svg) {
          svg.classList.add('scale-125');
          setTimeout(() => svg.classList.remove('scale-125'), 200);
        }
      }
      updateRatingUI();
      saveChatSession();
    });

    thumbsDownBtn.addEventListener('click', () => {
      if (messageRatings[id] === 'down') {
        delete messageRatings[id];
      } else {
        messageRatings[id] = 'down';
        const svg = thumbsDownBtn.querySelector('svg');
        if (svg) {
          svg.classList.add('scale-125');
          setTimeout(() => svg.classList.remove('scale-125'), 200);
        }
      }
      updateRatingUI();
      saveChatSession();
    });

    // Run once initially to style according to existing state if re-rendered
    updateRatingUI();

    controlsDiv.appendChild(thumbsUpBtn);
    controlsDiv.appendChild(thumbsDownBtn);

    metaLabel.appendChild(controlsDiv);
    messageBody.innerHTML = '';
  }

  const reactionsContainer = document.createElement('div');
  reactionsContainer.id = `${id}-reactions`;
  reactionsContainer.className = `flex flex-wrap gap-1 mt-1 ${role === 'user' ? 'justify-end' : 'justify-start'} message-reactions-container hidden`;

  const threadIndicator = document.createElement('div');
  threadIndicator.id = `${id}-thread-indicator`;
  threadIndicator.className = `mt-1.5 flex ${role === 'user' ? 'justify-end' : 'justify-start'} message-thread-container hidden`;

  if (role === 'user') {
    contentWrapper.appendChild(metaLabel);
    contentWrapper.appendChild(messageBody);
    contentWrapper.appendChild(reactionsContainer);
    contentWrapper.appendChild(threadIndicator);
    bubbleWrapper.appendChild(contentWrapper);
    bubbleWrapper.appendChild(avatar);
  } else {
    contentWrapper.appendChild(metaLabel);
    contentWrapper.appendChild(messageBody);
    contentWrapper.appendChild(reactionsContainer);
    contentWrapper.appendChild(threadIndicator);
    bubbleWrapper.appendChild(avatar);
    bubbleWrapper.appendChild(contentWrapper);
  }

  // Trigger immediate deferred render of any saved reactions on restore
  setTimeout(() => {
    renderReactions(id);
    renderThreadIndicator(id);
  }, 0);

  return { bubbleWrapper, messageBody };
}

/**
 * Updates a user message indicator to display a "Seen" (processed by AI) status tick (double tick).
 */
function markUserMessageSeen(userId: string) {
  const statusSpan = document.getElementById(`${userId}-status`);
  if (statusSpan) {
    statusSpan.className = "inline-flex items-center text-indigo-400 status-indicator transition-all duration-200";
    statusSpan.title = "Seen";
    statusSpan.innerHTML = `
      <svg class="w-3.5 h-3.5 status-icon animate-fadeIn" fill="none" viewBox="0 0 24 24" stroke="currentColor">
        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7M11 13l4 4L23 7" />
      </svg>
    `;
  }
}

/**
 * Handles smooth auto-scroll to the bottom of the active scroll view.
 */
function scrollToBottom() {
  chatWindow.scrollTo({
    top: chatWindow.scrollHeight,
    behavior: 'smooth'
  });
}

/**
 * Toggles interface disabled states, inputs, and loader animations.
 */
function setGenerating(generating: boolean) {
  isGenerating = generating;
  if (generating) {
    chatInput.disabled = true;
    sendBtn.disabled = true;
    clearChatBtn.disabled = true;
    exportChatBtn.disabled = true;
    exportChatBtn.classList.add('opacity-40', 'cursor-not-allowed');
    if (recordBtn) {
      recordBtn.disabled = true;
      recordBtn.classList.add('opacity-40', 'cursor-not-allowed');
    }
    inputLoading.classList.remove('hidden');
    
    // Stop recording if active when a generate starts
    if (isRecording) {
      stopRecording();
    }
  } else {
    chatInput.disabled = false;
    clearChatBtn.disabled = false;
    if (recordBtn) {
      const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
      if (SpeechRecognition) {
        recordBtn.disabled = false;
        recordBtn.classList.remove('opacity-40', 'cursor-not-allowed');
      }
    }
    inputLoading.classList.add('hidden');
    chatInput.focus();
    updateInputState();
    updateExportButtonState();
  }
}

/**
 * Updates the disabled attributes of the send button based on input content.
 */
function updateInputState() {
  const value = chatInput.value.trim();
  sendBtn.disabled = value.length === 0 || isGenerating;
}

/**
 * Handles sending messages to the active Gemini Chat session and streams responses.
 */
async function handleSendMessage(text: string) {
  const trimmedText = text.trim();
  if (!trimmedText || isGenerating) return;

  // Stop any active text-to-speech readouts
  if ('speechSynthesis' in window) {
    window.speechSynthesis.cancel();
  }

  // Reset input field and lock interaction states
  chatInput.value = '';
  updateInputState();

  // Clear any active search on sending a message
  if (searchInputField && searchInputField.value) {
    searchInputField.value = '';
    filterChatHistory('');
  }

  setGenerating(true);

  // Transition UI states away from home view
  welcomeCard.classList.add('hidden');
  suggestionsGrid.classList.add('hidden');
  messagesList.classList.remove('hidden');

  // 1. Render User message in UI
  const userId = `msg-user-${Date.now()}`;
  const { bubbleWrapper: userBubble, messageBody: userBody } = createMessageBubble('user', userId);
  userBody.textContent = trimmedText;
  userBody.dataset.rawMarkdown = trimmedText;
  messagesList.appendChild(userBubble);
  scrollToBottom();
  updateWordCount();
  saveChatSession();

  // 2. Prepare AI message slot
  const aiId = `msg-model-${Date.now()}`;
  const { bubbleWrapper: aiBubble, messageBody: aiBody } = createMessageBubble('model', aiId);

  // Uncover typing indicator before stream connection
  typingIndicator.classList.remove('hidden');
  scrollToBottom();

  // Lazy initialize the Gemini client if needed
  if (!chatInstance) {
    initGemini();
    if (!chatInstance) {
      typingIndicator.classList.add('hidden');
      setGenerating(false);
      return;
    }
  }

  try {
    const responseStream = await chatInstance.sendMessageStream({
      message: trimmedText
    });

    let accumulatedText = '';
    const functionCalls: any[] = [];

    for await (const chunk of responseStream) {
      if (chunk.functionCalls && chunk.functionCalls.length > 0) {
        functionCalls.push(...chunk.functionCalls);
      }

      const textChunk = chunk.text || '';
      if (textChunk) {
        // Once data starts streaming, dismiss loader indicators
        if (!typingIndicator.classList.contains('hidden')) {
          typingIndicator.classList.add('hidden');
          messagesList.appendChild(aiBubble);
        }

        accumulatedText += textChunk;

        // Render updated markdown content
        const parsedHtml = await marked.parse(accumulatedText);
        aiBody.innerHTML = parsedHtml;
        aiBody.dataset.rawMarkdown = accumulatedText;
        scrollToBottom();
        updateWordCount();
      }
    }

    // Check if there are any function calls returned
    if (functionCalls.length > 0) {
      typingIndicator.classList.add('hidden');
      markUserMessageSeen(userId);
      
      for (const call of functionCalls) {
        if (call.name === 'generateImage') {
          await handleImageGenerationToolCall(aiId, call.id, call.args);
        }
      }
      return;
    }

    // Safeguard check if stream completed with no chunk events
    if (!typingIndicator.classList.contains('hidden')) {
      typingIndicator.classList.add('hidden');
      messagesList.appendChild(aiBubble);
      aiBody.innerHTML = await marked.parse(accumulatedText || 'No response details received.');
      aiBody.dataset.rawMarkdown = accumulatedText || 'No response details received.';
      scrollToBottom();
    }
    updateWordCount();

    // Mark the user's message as successfully processed (Seen)
    markUserMessageSeen(userId);

  } catch (error) {
    console.error("Gemini pipeline error:", error);
    typingIndicator.classList.add('hidden');

    if (!aiBubble.parentNode) {
      messagesList.appendChild(aiBubble);
    }

    aiBody.innerHTML = `
      <div class="text-red-400 font-medium flex items-center gap-2 mb-1.5">
        <svg class="w-4 h-4 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
        </svg>
        Error Generating Response
      </div>
      <p class="text-xs text-red-300/80 leading-relaxed">
        ${error instanceof Error ? error.message : String(error)}
      </p>
    `;
    aiBody.dataset.rawMarkdown = `Error Generating Response: ${error instanceof Error ? error.message : String(error)}`;
    scrollToBottom();
  } finally {
    setGenerating(false);
    saveChatSession();
  }
}

/**
 * Resets the entire conversational state and clears message lists.
 */
function handleClearChat() {
  if (isGenerating) return;

  // Stop any active text-to-speech readouts
  if ('speechSynthesis' in window) {
    window.speechSynthesis.cancel();
  }

  // Flush current lists
  messagesList.innerHTML = '';
  messagesList.classList.add('hidden');

  // Clear message ratings
  for (const key in messageRatings) {
    delete messageRatings[key];
  }

  // Clear message reactions
  for (const key in messageReactions) {
    delete messageReactions[key];
  }

  // Clear side-threads
  for (const key in sideThreads) {
    delete sideThreads[key];
  }
  activeThreadParentId = null;
  threadSidebar.classList.add('hidden');

  // Clear pinned messages state
  pinnedMessageIds.clear();
  renderPinnedSidebarList();

  // Clear saved chat session in localStorage
  localStorage.removeItem('shadow_chat_saved_session');

  // Return home welcome view elements
  welcomeCard.classList.remove('hidden');
  suggestionsGrid.classList.remove('hidden');

  // Trigger a clean initialization for new thread context
  initGemini();

  // Reset active search input on clearing chat
  if (searchInputField) {
    searchInputField.value = '';
    const noResultsNotice = document.getElementById('search-no-results-notice');
    if (noResultsNotice) {
      noResultsNotice.remove();
    }
    clearSearchBtn.classList.add('hidden');
    clearSearchBtn.classList.remove('flex');
  }

  chatInput.value = '';
  updateInputState();
  updateExportButtonState();
  updateWordCount();
  chatInput.focus();
}

/**
 * Dynamically updates the active state and style parameters of the export button.
 */
function updateExportButtonState() {
  const hasMessages = messagesList.children.length > 0;
  exportChatBtn.disabled = !hasMessages || isGenerating;
  
  if (exportChatBtn.disabled) {
    exportChatBtn.classList.add('opacity-40', 'cursor-not-allowed');
    exportChatBtn.classList.remove('hover:text-zinc-200', 'hover:bg-zinc-900');
  } else {
    exportChatBtn.classList.remove('opacity-40', 'cursor-not-allowed');
    exportChatBtn.classList.add('hover:text-zinc-200', 'hover:bg-zinc-900');
  }
}

/**
 * Calculates and updates the word count of the entire active conversation.
 */
function updateWordCount() {
  const wordCountVal = document.getElementById('word-count-val') as HTMLSpanElement;
  if (!wordCountVal) return;

  const bubbles = Array.from(messagesList.children);
  let totalWords = 0;

  bubbles.forEach((bubble) => {
    const id = bubble.id;
    if (!id) return;

    if (id.startsWith('msg-user-') || id.startsWith('msg-model-')) {
      const body = document.getElementById(`${id}-body`);
      if (body) {
        const text = body.textContent || body.innerText || '';
        // Split by whitespace and filter out empty strings
        const words = text.trim().split(/\s+/).filter(word => word.length > 0);
        totalWords += words.length;
      }
    }
  });

  wordCountVal.textContent = totalWords.toLocaleString();
}

/**
 * Filters existing conversation message bubbles in real-time by a search keyword.
 */
function filterChatHistory(keyword: string) {
  const query = keyword.trim().toLowerCase();
  const bubbles = Array.from(messagesList.children);
  
  if (query) {
    clearSearchBtn.classList.remove('hidden');
    clearSearchBtn.classList.add('flex');
  } else {
    clearSearchBtn.classList.add('hidden');
    clearSearchBtn.classList.remove('flex');
  }

  let matchingCount = 0;
  let totalConversationalBubbles = 0;

  bubbles.forEach((bubble: any) => {
    const id = bubble.id;
    if (!id) return;

    if (id.startsWith('msg-user-') || id.startsWith('msg-model-')) {
      totalConversationalBubbles++;
      const body = document.getElementById(`${id}-body`);
      if (body) {
        const text = (body.textContent || body.innerText || '').toLowerCase();
        if (text.includes(query)) {
          bubble.style.display = 'flex';
          matchingCount++;
        } else {
          bubble.style.display = 'none';
        }
      }
    } else if (id.startsWith('system-msg-')) {
      if (query) {
        bubble.style.display = 'none';
      } else {
        bubble.style.display = 'flex';
      }
    }
  });

  let noResultsNotice = document.getElementById('search-no-results-notice');
  if (query && matchingCount === 0 && totalConversationalBubbles > 0) {
    if (!noResultsNotice) {
      noResultsNotice = document.createElement('div');
      noResultsNotice.id = 'search-no-results-notice';
      noResultsNotice.className = "p-6 bg-zinc-900 border border-zinc-800 rounded-2xl text-zinc-400 text-xs max-w-sm mx-auto text-center my-6 animate-fadeIn flex flex-col items-center justify-center gap-3";
      noResultsNotice.innerHTML = `
        <div class="w-10 h-10 rounded-full bg-zinc-950 flex items-center justify-center border border-zinc-800/80">
          <svg class="w-5 h-5 text-zinc-500" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1.5" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
          </svg>
        </div>
        <div>
          <p class="font-medium text-zinc-300 text-sm mb-1">No matching messages</p>
          <p class="text-zinc-500 leading-relaxed">We couldn't find any messages matching "<strong>${keyword}</strong>".</p>
        </div>
      `;
      messagesList.appendChild(noResultsNotice);
    } else {
      const strongTag = noResultsNotice.querySelector('strong');
      if (strongTag) strongTag.textContent = keyword;
      noResultsNotice.style.display = 'flex';
    }
  } else {
    if (noResultsNotice) {
      noResultsNotice.style.display = 'none';
    }
  }
}

/**
 * Toggles the keyboard shortcuts modal with a smooth fade/scale animation.
 */
function toggleShortcutsModal(show?: boolean) {
  if (!shortcutsModal || !shortcutsModalContent) return;

  const shouldShow = typeof show === 'boolean' ? show : shortcutsModal.classList.contains('hidden');

  if (shouldShow) {
    // Show modal container
    shortcutsModal.classList.remove('hidden');
    // Force a paint reflow so transition works
    void shortcutsModal.offsetWidth;
    // Apply visual visible states
    shortcutsModal.classList.remove('opacity-0');
    shortcutsModal.classList.add('opacity-100');
    shortcutsModalContent.classList.remove('scale-95');
    shortcutsModalContent.classList.add('scale-100');
  } else {
    // Remove visual visible states
    shortcutsModal.classList.remove('opacity-100');
    shortcutsModal.classList.add('opacity-0');
    shortcutsModalContent.classList.remove('scale-100');
    shortcutsModalContent.classList.add('scale-95');
    
    // Wait for transition to finish before adding hidden
    setTimeout(() => {
      if (shortcutsModal.classList.contains('opacity-0')) {
        shortcutsModal.classList.add('hidden');
      }
    }, 200);
  }
}

let activeSummaryText = "";

/**
 * Toggles the summary modal with a smooth fade/scale animation.
 */
function toggleSummaryModal(show?: boolean) {
  if (!summaryModal || !summaryModalContent) return;

  const shouldShow = typeof show === 'boolean' ? show : summaryModal.classList.contains('hidden');

  if (shouldShow) {
    // Show modal container
    summaryModal.classList.remove('hidden');
    // Force a paint reflow so transition works
    void summaryModal.offsetWidth;
    // Apply visual visible states
    summaryModal.classList.remove('opacity-0');
    summaryModal.classList.add('opacity-100');
    summaryModalContent.classList.remove('scale-95');
    summaryModalContent.classList.add('scale-100');

    // Trigger summary generation on display
    generateChatSummary();
  } else {
    // Remove visual visible states
    summaryModal.classList.remove('opacity-100');
    summaryModal.classList.add('opacity-0');
    summaryModalContent.classList.remove('scale-100');
    summaryModalContent.classList.add('scale-95');
    
    // Wait for transition to finish before adding hidden
    setTimeout(() => {
      if (summaryModal.classList.contains('opacity-0')) {
        summaryModal.classList.add('hidden');
      }
    }, 200);
  }
}

function showSummaryModalEmpty() {
  summarySkeleton.classList.add('hidden');
  summaryContent.classList.add('hidden');
  summaryEmptyState.classList.remove('hidden');
  copySummaryBtn.classList.add('hidden');
}

function showSummaryModalLoading() {
  summarySkeleton.classList.remove('hidden');
  summaryContent.classList.add('hidden');
  summaryEmptyState.classList.add('hidden');
  copySummaryBtn.classList.add('hidden');
}

function showSummaryModalContent(html: string) {
  summarySkeleton.classList.add('hidden');
  summaryContent.innerHTML = html;
  summaryContent.classList.remove('hidden');
  summaryEmptyState.classList.add('hidden');
  copySummaryBtn.classList.remove('hidden');
  copySummaryBtn.classList.add('flex');
  copySummaryBtnText.textContent = "Copy Summary";
}

function showSummaryModalError(errorMsg: string) {
  summarySkeleton.classList.add('hidden');
  summaryContent.innerHTML = `
    <div class="p-3 bg-red-950/30 border border-red-900/40 rounded-xl text-red-200 text-xs">
      <p class="font-semibold mb-1 text-red-400">Failed to generate summary</p>
      <p class="opacity-90 leading-relaxed">${errorMsg}</p>
    </div>
  `;
  summaryContent.classList.remove('hidden');
  summaryEmptyState.classList.add('hidden');
  copySummaryBtn.classList.add('hidden');
}

async function generateChatSummary() {
  if (!ai) {
    initGemini();
  }
  if (!ai) {
    showSummaryModalError("Gemini client could not be initialized.");
    return;
  }

  const bubbles = Array.from(messagesList.children);
  const validBubbles = bubbles.filter(bubble => {
    const id = bubble.id;
    return id && (id.startsWith('msg-user-') || id.startsWith('msg-model-'));
  });

  if (validBubbles.length === 0) {
    showSummaryModalEmpty();
    return;
  }

  showSummaryModalLoading();

  let conversationText = "";
  validBubbles.forEach(bubble => {
    const id = bubble.id;
    const role = id.startsWith('msg-user-') ? 'User' : 'Shadow Chat (AI)';
    const body = document.getElementById(`${id}-body`);
    if (body) {
      const text = body.textContent || body.innerText || '';
      conversationText += `${role}: ${text.trim()}\n\n`;
    }
  });

  try {
    const response = await ai.models.generateContent({
      model: activeModel,
      contents: `Please read the following conversation between the User and the AI, then provide a brief, professional, and elegant summary of the discussion, key topics covered, and any action items or conclusions reached. Format your summary beautifully using Markdown.

Conversation:
${conversationText}`,
      config: {
        systemInstruction: "You are a concise, professional coordinator. Provide an elegant, structured summary of the conversation in rich Markdown format. Keep the summary dense, beautiful, and highly structured with bullet points. Avoid preamble or introductory text, start directly with the summary headers.",
      }
    });

    const summaryText = response.text || 'No summary could be generated.';
    activeSummaryText = summaryText;

    // Parse Markdown to HTML using marked
    const htmlContent = await marked.parse(summaryText);
    showSummaryModalContent(htmlContent);
  } catch (error) {
    console.error("Failed to generate summary:", error);
    showSummaryModalError(error instanceof Error ? error.message : String(error));
  }
}

function handleCopySummary() {
  if (!activeSummaryText) return;
  navigator.clipboard.writeText(activeSummaryText).then(() => {
    copySummaryBtnText.textContent = "Copied!";
    setTimeout(() => {
      copySummaryBtnText.textContent = "Copy Summary";
    }, 2000);
  }).catch(err => {
    console.error("Failed to copy summary:", err);
  });
}

/**
 * Global Keyboard Shortcuts Manager
 */
function handleGlobalKeyDown(e: KeyboardEvent) {
  // 1. Ctrl + / (Toggle Shortcuts Modal)
  if ((e.ctrlKey || e.metaKey) && e.key === '/') {
    e.preventDefault();
    toggleShortcutsModal();
    return;
  }

  // 2. Escape Key (Dismiss modal, clear search, stop voice reading)
  if (e.key === 'Escape') {
    // Check if modal is active, close it first
    if (shortcutsModal && !shortcutsModal.classList.contains('hidden')) {
      toggleShortcutsModal(false);
      return;
    }
    if (summaryModal && !summaryModal.classList.contains('hidden')) {
      toggleSummaryModal(false);
      return;
    }
    // If search is active, clear it or unfocus it
    if (searchInputField && document.activeElement === searchInputField) {
      if (searchInputField.value) {
        searchInputField.value = '';
        filterChatHistory('');
      }
      searchInputField.blur();
      chatInput.focus();
      return;
    }
    // Cancel active TTS speaking
    if ('speechSynthesis' in window && window.speechSynthesis.speaking) {
      window.speechSynthesis.cancel();
      // Restore other buttons
      document.querySelectorAll('.listen-btn-state.is-speaking').forEach((btn: any) => {
        btn.classList.remove('is-speaking', 'text-rose-400', 'hover:text-rose-300');
        btn.classList.add('text-zinc-500', 'hover:text-indigo-400');
        const txt = btn.querySelector('.listen-text');
        if (txt) txt.textContent = 'Listen';
        const icon = btn.querySelector('.listen-icon');
        if (icon) {
          icon.innerHTML = `
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15.536 8.464a5 5 0 010 7.072m2.828-9.9a9 9 0 010 12.728M5.586 15H4a1 1 0 01-1-1v-4a1 1 0 011-1h1.586l4.707-4.707C10.923 3.663 12 4.109 12 5v14c0 .891-1.077 1.337-1.707.707L5.586 15z" />
          `;
        }
      });
      return;
    }
  }

  // 3. Ctrl + K (Focus / Toggle search)
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    if (searchInputField) {
      if (document.activeElement === searchInputField) {
        // If already focused, clear search or unfocus
        if (searchInputField.value) {
          searchInputField.value = '';
          filterChatHistory('');
        } else {
          searchInputField.blur();
          chatInput.focus();
        }
      } else {
        searchInputField.focus();
        searchInputField.select();
      }
    }
    return;
  }

  // 4. Alt + V (Toggle voice recording)
  if (e.altKey && e.key.toLowerCase() === 'v') {
    e.preventDefault();
    toggleRecording();
    return;
  }

  // 5. Ctrl + Shift + X (Clear Chat)
  if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 'x') {
    e.preventDefault();
    handleClearChat();
    return;
  }

  // 6. Ctrl + Shift + S (Export Chat)
  if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === 's') {
    e.preventDefault();
    handleExportChat();
    return;
  }

  // 7. Ctrl + Enter (Send Message)
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    if (document.activeElement === chatInput) {
      e.preventDefault();
      handleSendMessage(chatInput.value);
    }
  }
}

/**
 * Compiles the existing conversation history into a beautifully structured text document and triggers local download.
 */
function handleExportChat() {
  const bubbles = Array.from(messagesList.children);
  if (bubbles.length === 0) return;

  let fileContent = "==================================================\n";
  fileContent += "        SHADOW CHAT - CONVERSATION EXPORT         \n";
  fileContent += `  Date Exported: ${new Date().toLocaleString()}\n`;
  fileContent += "==================================================\n\n";

  let messageIndex = 1;
  bubbles.forEach((bubble) => {
    const id = bubble.id;
    if (!id) return;

    if (id.startsWith('msg-user-')) {
      const body = document.getElementById(`${id}-body`);
      if (body) {
        const text = body.textContent || body.innerText || '';
        fileContent += `[${messageIndex++}] USER:\n${text.trim()}\n\n`;
      }
    } else if (id.startsWith('msg-model-')) {
      const body = document.getElementById(`${id}-body`);
      if (body) {
        const text = body.textContent || body.innerText || '';
        const rating = messageRatings[id];
        const ratingStr = rating ? ` [Rating: ${rating === 'up' ? 'Thumbs Up' : 'Thumbs Down'}]` : '';
        fileContent += `[${messageIndex++}] SHADOW${ratingStr}:\n${text.trim()}\n\n`;
      }
    } else if (id.startsWith('system-msg-')) {
      const text = bubble.textContent || bubble.innerText || '';
      fileContent += `[SYSTEM NOTIFICATION]:\n${text.trim().replace(/\s+/g, ' ')}\n\n`;
    }
  });

  fileContent += "==================================================\n";
  fileContent += "            End of Exported Conversation          \n";
  fileContent += "==================================================\n";

  try {
    const blob = new Blob([fileContent], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const downloadAnchor = document.createElement('a');
    
    // Create elegant timestamped filename
    const dateStamp = new Date().toISOString().replace(/T/, '_').replace(/\..+/, '').replace(/:/g, '-');
    downloadAnchor.href = url;
    downloadAnchor.download = `shadow_chat_history_${dateStamp}.txt`;
    
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    document.body.removeChild(downloadAnchor);
    URL.revokeObjectURL(url);
  } catch (err) {
    console.error("Failed to export file:", err);
  }
}

/**
 * Setup and initialize the Web Speech API recognition interface.
 */
function initSpeechRecognition() {
  const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
  if (!SpeechRecognition) {
    if (recordBtn) {
      recordBtn.disabled = true;
      recordBtn.title = "Voice recognition not supported in this browser";
      recordBtn.classList.add('opacity-40', 'cursor-not-allowed');
    }
    return;
  }

  recognition = new SpeechRecognition();
  recognition.continuous = false;
  recognition.interimResults = false;
  recognition.lang = 'en-US';

  recognition.onstart = () => {
    isRecording = true;
    if (recordActiveIndicator) {
      recordActiveIndicator.classList.remove('hidden');
    }
    if (recordBtn) {
      recordBtn.classList.add('text-rose-500', 'border-rose-500/50', 'bg-rose-950/20');
      recordBtn.classList.remove('text-zinc-400', 'border-zinc-800', 'bg-zinc-900');
    }
    if (chatInput) {
      chatInput.placeholder = "Listening... Speak clearly.";
    }
  };

  recognition.onresult = (event: any) => {
    const transcript = event.results[0][0].transcript;
    if (transcript && chatInput) {
      const currentVal = chatInput.value.trim();
      if (currentVal) {
        chatInput.value = currentVal + ' ' + transcript;
      } else {
        chatInput.value = transcript;
      }
      updateInputState();
    }
  };

  recognition.onerror = (event: any) => {
    console.error("Speech Recognition Error:", event.error);
    stopRecording();
    if (event.error === 'not-allowed') {
      showSystemMessage(
        "Microphone Access Denied", 
        "Please grant microphone permissions in your browser settings to use voice transcription with Shadow Chat."
      );
    }
  };

  recognition.onend = () => {
    stopRecording();
  };
}

/**
 * Stops any active recording process and restores the UI.
 */
function stopRecording() {
  isRecording = false;
  if (recordActiveIndicator) {
    recordActiveIndicator.classList.add('hidden');
  }
  if (recordBtn) {
    recordBtn.classList.remove('text-rose-500', 'border-rose-500/50', 'bg-rose-950/20');
    recordBtn.classList.add('text-zinc-400', 'border-zinc-800', 'bg-zinc-900');
  }
  if (chatInput) {
    chatInput.placeholder = "Type your message here...";
  }
  try {
    if (recognition) {
      recognition.stop();
    }
  } catch (e) {
    // Ignore already stopped/not-started errors
  }
}

/**
 * Toggles the speech recognition capture session.
 */
function toggleRecording() {
  if (isGenerating) return;

  if (!recognition) {
    initSpeechRecognition();
  }

  if (!recognition) return;

  if (isRecording) {
    stopRecording();
  } else {
    try {
      recognition.start();
    } catch (e) {
      console.error("Failed to start speech recognition:", e);
    }
  }
}

/**
 * Checks if the user's browser supports voice speech recognition.
 */
function checkSpeechSupport() {
  const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
  if (!SpeechRecognition && recordBtn) {
    recordBtn.disabled = true;
    recordBtn.title = "Voice recognition not supported in this browser";
    recordBtn.classList.add('opacity-40', 'cursor-not-allowed');
  }
}

/**
 * Binds active event handlers for user interactive control layers.
 */
function setupEventListeners() {
  // Global click listener to close all reaction popovers
  document.addEventListener('click', () => {
    document.querySelectorAll('.reaction-menu-popover').forEach((popover) => {
      popover.classList.add('hidden');
    });
  });

  // Clear Session Action
  clearChatBtn.addEventListener('click', handleClearChat);

  // Export Session Action
  exportChatBtn.addEventListener('click', handleExportChat);

  // Model Selection Dropdown Handler
  modelSelect.addEventListener('change', () => {
    const oldModel = activeModel;
    activeModel = modelSelect.value;
    
    // Retrieve previous history to preserve context across model toggles
    let previousHistory = [];
    if (chatInstance) {
      try {
        previousHistory = chatInstance.getHistory();
      } catch (e) {
        console.warn("Could not retrieve history for model migration:", e);
      }
    }

    try {
      if (!ai) {
        initGemini();
      } else {
        chatInstance = createChatInstance(previousHistory);
      }

      // Show system notification bubble in the chat view
      const systemId = `system-msg-model-${Date.now()}`;
      const notifyDiv = document.createElement('div');
      notifyDiv.id = systemId;
      notifyDiv.className = "p-3 bg-zinc-900 border border-zinc-800 rounded-xl text-zinc-400 text-xs max-w-sm mx-auto text-center my-3 animate-fadeIn flex items-center justify-center gap-2";
      notifyDiv.innerHTML = `
        <svg class="w-3.5 h-3.5 text-indigo-400 flex-shrink-0 animate-pulse" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z" />
        </svg>
        <span>Model changed to <strong>${modelSelect.options[modelSelect.selectedIndex].text}</strong></span>
      `;
      
      // Ensure the message container is visible if this is the first interaction
      welcomeCard.classList.add('hidden');
      suggestionsGrid.classList.add('hidden');
      messagesList.classList.remove('hidden');

      messagesList.appendChild(notifyDiv);
      scrollToBottom();
      updateExportButtonState();
      saveChatSession();
    } catch (error) {
      console.error("Failed to swap model:", error);
      showSystemMessage(
        "Model Toggling Error",
        `Could not activate model ${activeModel}. Falling back to previous session.`
      );
      activeModel = oldModel;
      modelSelect.value = oldModel;
    }
  });

  // Persona Selection Dropdown Handler
  personaSelect.addEventListener('change', () => {
    const oldPersona = activePersona;
    activePersona = personaSelect.value;
    
    // Retrieve previous history to preserve context across persona toggles
    let previousHistory = [];
    if (chatInstance) {
      try {
        previousHistory = chatInstance.getHistory();
      } catch (e) {
        console.warn("Could not retrieve history for persona migration:", e);
      }
    }

    try {
      if (!ai) {
        initGemini();
      } else {
        chatInstance = createChatInstance(previousHistory);
      }

      // Show system notification bubble in the chat view
      const systemId = `system-msg-persona-${Date.now()}`;
      const notifyDiv = document.createElement('div');
      notifyDiv.id = systemId;
      notifyDiv.className = "p-3 bg-zinc-900 border border-zinc-800 rounded-xl text-zinc-400 text-xs max-w-sm mx-auto text-center my-3 animate-fadeIn flex items-center justify-center gap-2";
      notifyDiv.innerHTML = `
        <svg class="w-3.5 h-3.5 text-indigo-400 flex-shrink-0 animate-pulse" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z" />
        </svg>
        <span>Persona changed to <strong>${personaSelect.options[personaSelect.selectedIndex].text}</strong></span>
      `;
      
      // Ensure the message container is visible if this is the first interaction
      welcomeCard.classList.add('hidden');
      suggestionsGrid.classList.add('hidden');
      messagesList.classList.remove('hidden');

      messagesList.appendChild(notifyDiv);
      scrollToBottom();
      updateExportButtonState();
      saveChatSession();
    } catch (error) {
      console.error("Failed to swap persona:", error);
      showSystemMessage(
        "Persona Swap Error", 
        `Could not re-initialize the chat session with persona ${activePersona}: ${error instanceof Error ? error.message : String(error)}`
      );
      activePersona = oldPersona;
      personaSelect.value = oldPersona;
    }
  });

  // Keyboard and Input Listeners
  chatInput.addEventListener('input', updateInputState);
  chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage(chatInput.value);
    }
  });

  // Explicit Send Action
  sendBtn.addEventListener('click', () => {
    handleSendMessage(chatInput.value);
  });

  // Voice Recording Capture Action
  if (recordBtn) {
    recordBtn.addEventListener('click', toggleRecording);
  }

  // Conversation History Search Listeners
  if (searchInputField) {
    searchInputField.addEventListener('input', () => {
      filterChatHistory(searchInputField.value);
    });
  }

  if (clearSearchBtn) {
    clearSearchBtn.addEventListener('click', () => {
      searchInputField.value = '';
      filterChatHistory('');
      searchInputField.focus();
    });
  }

  // Suggested Actions Layout
  const suggestions = ['suggest-1', 'suggest-2', 'suggest-3'];
  suggestions.forEach((id) => {
    const btn = document.getElementById(id);
    if (btn) {
      btn.addEventListener('click', () => {
        const prompt = btn.getAttribute('data-prompt');
        if (prompt) {
          handleSendMessage(prompt);
        }
      });
    }
  });

  // Global Keyboard Event Listener
  window.addEventListener('keydown', handleGlobalKeyDown);

  // Toggle Keyboard Shortcuts Modal Interactions
  if (shortcutsBtn) {
    shortcutsBtn.addEventListener('click', () => {
      toggleShortcutsModal();
    });
  }

  if (closeShortcutsBtn) {
    closeShortcutsBtn.addEventListener('click', () => {
      toggleShortcutsModal(false);
    });
  }

  if (shortcutsModal) {
    shortcutsModal.addEventListener('click', (e) => {
      if (e.target === shortcutsModal) {
        toggleShortcutsModal(false);
      }
    });
  }

  // Toggle Chat Summary Modal Interactions
  if (summarizeBtn) {
    summarizeBtn.addEventListener('click', () => {
      toggleSummaryModal();
    });
  }

  if (closeSummaryBtn) {
    closeSummaryBtn.addEventListener('click', () => {
      toggleSummaryModal(false);
    });
  }

  if (summaryModal) {
    summaryModal.addEventListener('click', (e) => {
      if (e.target === summaryModal) {
        toggleSummaryModal(false);
      }
    });
  }

  if (copySummaryBtn) {
    copySummaryBtn.addEventListener('click', () => {
      handleCopySummary();
    });
  }

  // Toggle Pinned Sidebar event listeners
  if (togglePinnedBtn) {
    togglePinnedBtn.addEventListener('click', () => {
      togglePinnedSidebar();
    });
  }

  if (closePinnedBtn) {
    closePinnedBtn.addEventListener('click', () => {
      togglePinnedSidebar(false);
    });
  }

  // Side-Thread Event Listeners
  if (closeThreadBtn) {
    closeThreadBtn.addEventListener('click', () => {
      closeThreadSidebar();
    });
  }

  if (threadInput) {
    threadInput.addEventListener('input', () => {
      threadSendBtn.disabled = threadInput.value.trim().length === 0 || isThreadGenerating;
    });

    threadInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSendThreadReply();
      }
    });
  }

  if (threadSendBtn) {
    threadSendBtn.addEventListener('click', () => {
      handleSendThreadReply();
    });
  }
}

/**
 * Saves the current chat session to localStorage for persistence across browser reloads.
 */
function saveChatSession() {
  try {
    const bubbles = Array.from(messagesList.children);
    const savedMessages: SavedMessage[] = [];

    bubbles.forEach((bubble) => {
      const id = bubble.id;
      if (!id) return;

      if (id.startsWith('msg-user-')) {
        const body = document.getElementById(`${id}-body`) as HTMLDivElement;
        if (body) {
          savedMessages.push({
            id,
            role: 'user',
            rawMarkdown: body.dataset.rawMarkdown || body.textContent || ''
          });
        }
      } else if (id.startsWith('msg-model-')) {
        const body = document.getElementById(`${id}-body`) as HTMLDivElement;
        if (body) {
          savedMessages.push({
            id,
            role: 'model',
            rawMarkdown: body.dataset.rawMarkdown || body.innerText || ''
          });
        }
      } else if (id.startsWith('system-msg-')) {
        savedMessages.push({
          id,
          role: 'system',
          className: bubble.className,
          innerHTML: bubble.innerHTML
        });
      }
    });

    const sessionData = {
      messages: savedMessages,
      ratings: messageRatings,
      activeModel,
      activePersona,
      pinnedIds: Array.from(pinnedMessageIds),
      reactions: messageReactions,
      sideThreads: sideThreads
    };

    localStorage.setItem('shadow_chat_saved_session', JSON.stringify(sessionData));
  } catch (error) {
    console.warn("Could not save chat session to localStorage:", error);
  }
}

/**
 * Restores the chat session from localStorage, including state, layout, and active API instance history.
 */
async function restoreChatSession() {
  const savedDataStr = localStorage.getItem('shadow_chat_saved_session');
  if (!savedDataStr) {
    initGemini();
    renderPinnedSidebarList();
    return;
  }

  try {
    const sessionData = JSON.parse(savedDataStr);
    
    if (sessionData.activeModel) {
      activeModel = sessionData.activeModel;
      modelSelect.value = activeModel;
    }
    if (sessionData.activePersona) {
      activePersona = sessionData.activePersona;
      personaSelect.value = activePersona;
    }

    if (sessionData.ratings) {
      Object.assign(messageRatings, sessionData.ratings);
    }

    if (sessionData.pinnedIds) {
      pinnedMessageIds.clear();
      sessionData.pinnedIds.forEach((id: string) => pinnedMessageIds.add(id));
    }

    if (sessionData.reactions) {
      Object.assign(messageReactions, sessionData.reactions);
    }

    if (sessionData.sideThreads) {
      Object.assign(sideThreads, sessionData.sideThreads);
    }

    const savedMessages: SavedMessage[] = sessionData.messages || [];
    if (savedMessages.length > 0) {
      welcomeCard.classList.add('hidden');
      suggestionsGrid.classList.add('hidden');
      messagesList.classList.remove('hidden');

      for (const msg of savedMessages) {
        if (msg.role === 'user') {
          const { bubbleWrapper: userBubble, messageBody: userBody } = createMessageBubble('user', msg.id);
          userBody.textContent = msg.rawMarkdown || '';
          userBody.dataset.rawMarkdown = msg.rawMarkdown || '';
          messagesList.appendChild(userBubble);
          markUserMessageSeen(msg.id);
        } else if (msg.role === 'model') {
          const { bubbleWrapper: aiBubble, messageBody: aiBody } = createMessageBubble('model', msg.id);
          const parsedHtml = await marked.parse(msg.rawMarkdown || '');
          aiBody.innerHTML = parsedHtml;
          aiBody.dataset.rawMarkdown = msg.rawMarkdown || '';
          messagesList.appendChild(aiBubble);
        } else if (msg.role === 'system') {
          const notifyDiv = document.createElement('div');
          notifyDiv.id = msg.id;
          if (msg.className) notifyDiv.className = msg.className;
          if (msg.innerHTML) notifyDiv.innerHTML = msg.innerHTML;
          messagesList.appendChild(notifyDiv);
        }
      }

      scrollToBottom();
      updateWordCount();
      updateExportButtonState();
    }

    // Render the pinned elements list sidebar
    renderPinnedSidebarList();

    const geminiHistory = savedMessages
      .filter(m => m.role === 'user' || m.role === 'model')
      .map(m => ({
        role: m.role,
        parts: [{ text: m.rawMarkdown || '' }]
      }));

    initGemini(geminiHistory);
  } catch (error) {
    console.error("Failed to restore saved chat session:", error);
    initGemini();
    renderPinnedSidebarList();
  }
}

/**
 * Creates and returns a beautifully styled pin button with responsive state handling.
 */
function createPinButton(id: string) {
  const pinBtn = document.createElement('button');
  pinBtn.className = 'text-zinc-500 dark:text-zinc-400 hover:text-indigo-600 dark:hover:text-indigo-400 transition-all flex items-center gap-1 cursor-pointer focus:outline-none py-0.5 px-1.5 rounded hover:bg-zinc-200 dark:hover:bg-zinc-900 pin-btn-state';
  pinBtn.title = 'Pin Message';
  
  const isPinned = pinnedMessageIds.has(id);
  pinBtn.innerHTML = `
    <svg class="w-3 h-3 pin-icon ${isPinned ? 'fill-indigo-600 text-indigo-600 dark:text-indigo-400' : ''}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <line x1="12" y1="17" x2="12" y2="22"></line>
      <path d="M5 17h14v-1.76a2 2 0 0 0-.44-1.24l-2.33-2.91A4 4 0 0 1 15 8.57V5a2 2 0 0 0-2-2h-2a2 2 0 0 0-2 2v3.57a4 4 0 0 1-1.23 2.52l-2.33 2.9A2 2 0 0 0 5 15.24Z"></path>
    </svg>
    <span class="pin-text text-[9px] font-normal">${isPinned ? 'Pinned' : 'Pin'}</span>
  `;
  
  pinBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    togglePinMessage(id);
  });
  
  return pinBtn;
}

/**
 * Toggles a message's pinned state and updates both message bubbles and the sidebar.
 */
function togglePinMessage(id: string) {
  if (pinnedMessageIds.has(id)) {
    pinnedMessageIds.delete(id);
  } else {
    pinnedMessageIds.add(id);
  }
  
  // Update the visual pin button state on any corresponding message bubbles
  updateMessagePinButtons(id);
  
  // Re-render the items list inside the pinned sidebar
  renderPinnedSidebarList();
  
  // Save current chat state
  saveChatSession();
}

/**
 * Syncs the visual active/inactive states of pin buttons inside chat bubbles.
 */
function updateMessagePinButtons(id: string) {
  const bubble = document.getElementById(id);
  if (!bubble) return;
  
  const isPinned = pinnedMessageIds.has(id);
  const pinBtns = bubble.querySelectorAll('.pin-btn-state');
  pinBtns.forEach((btn: any) => {
    const pinText = btn.querySelector('.pin-text');
    if (pinText) {
      pinText.textContent = isPinned ? 'Pinned' : 'Pin';
    }
    const pinIcon = btn.querySelector('.pin-icon');
    if (pinIcon) {
      if (isPinned) {
        pinIcon.classList.add('fill-indigo-600', 'text-indigo-600', 'dark:text-indigo-400');
      } else {
        pinIcon.classList.remove('fill-indigo-600', 'text-indigo-600', 'dark:text-indigo-400');
      }
    }
  });
}

/**
 * Dynamically updates the pinned count badge on the header button.
 */
function updatePinnedBadge() {
  const count = pinnedMessageIds.size;
  if (count > 0) {
    pinnedBadge.textContent = String(count);
    pinnedBadge.classList.remove('hidden');
  } else {
    pinnedBadge.classList.add('hidden');
  }
}

/**
 * Resolves content details for a pinned item.
 */
function getPinnedMessageDetails(id: string) {
  const isUser = id.startsWith('msg-user-');
  const role: 'user' | 'model' = isUser ? 'user' : 'model';
  
  const body = document.getElementById(`${id}-body`) as HTMLDivElement;
  const rawText = body ? (body.dataset.rawMarkdown || body.innerText || body.textContent || '') : '';
  
  return {
    id,
    role,
    text: rawText
  };
}

/**
 * Smoothly scrolls the chat stream to focus on the selected pinned message.
 */
function jumpToMessage(id: string) {
  const bubble = document.getElementById(id);
  if (!bubble) return;
  
  bubble.scrollIntoView({ behavior: 'smooth', block: 'center' });
  
  // Focus Highlight/Pulse animation
  bubble.classList.add('ring-2', 'ring-indigo-500/50', 'ring-offset-2', 'dark:ring-offset-zinc-950', 'transition-all', 'duration-500', 'transform', 'scale-[1.01]');
  setTimeout(() => {
    bubble.classList.remove('ring-2', 'ring-indigo-500/50', 'ring-offset-2', 'dark:ring-offset-zinc-950', 'scale-[1.01]');
  }, 1500);

  // Auto close sidebar on mobile widths so user can see what they jumped to
  if (window.innerWidth < 768) {
    togglePinnedSidebar(false);
  }
}

/**
 * Toggles visibility of the pinned sidebar.
 */
function togglePinnedSidebar(forceState?: boolean) {
  if (!pinnedSidebar) return;
  const isCurrentlyHidden = pinnedSidebar.classList.contains('hidden');
  const shouldShow = forceState !== undefined ? forceState : isCurrentlyHidden;
  
  if (shouldShow) {
    pinnedSidebar.classList.remove('hidden');
    threadSidebar.classList.add('hidden');
    togglePinnedBtn?.classList.add('bg-zinc-100', 'dark:bg-zinc-900', 'text-indigo-600', 'dark:text-indigo-400');
  } else {
    pinnedSidebar.classList.add('hidden');
    togglePinnedBtn?.classList.remove('bg-zinc-100', 'dark:bg-zinc-900', 'text-indigo-600', 'dark:text-indigo-400');
  }
}

/**
 * Generates and updates the card list inside the pinned sidebar layout.
 */
function renderPinnedSidebarList() {
  if (!pinnedItemsContainer) return;
  
  // Clear container
  pinnedItemsContainer.innerHTML = '';
  
  if (pinnedMessageIds.size === 0) {
    if (pinnedEmptyState) pinnedEmptyState.classList.remove('hidden');
    pinnedItemsContainer.appendChild(pinnedEmptyState);
    updatePinnedBadge();
    return;
  }
  
  if (pinnedEmptyState) pinnedEmptyState.classList.add('hidden');
  
  pinnedMessageIds.forEach((id) => {
    const details = getPinnedMessageDetails(id);
    if (!details || !details.text) return; // Skip if no text found
    
    const card = document.createElement('div');
    card.className = 'p-3.5 rounded-xl bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-850 hover:border-indigo-500/30 dark:hover:border-indigo-400/20 shadow-sm flex flex-col gap-2.5 transition-all group';
    
    // Header
    const cardHeader = document.createElement('div');
    cardHeader.className = 'flex items-center justify-between text-[10px] text-zinc-500 font-medium border-b border-zinc-100 dark:border-zinc-800 pb-1.5';
    
    const roleSpan = document.createElement('span');
    roleSpan.className = 'flex items-center gap-1.5';
    if (details.role === 'user') {
      roleSpan.innerHTML = `
        <span class="w-1.5 h-1.5 rounded-full bg-indigo-500"></span>
        <span class="font-semibold text-zinc-700 dark:text-zinc-300">You (Prompt)</span>
      `;
    } else {
      roleSpan.innerHTML = `
        <span class="w-1.5 h-1.5 rounded-full bg-emerald-500"></span>
        <span class="font-semibold text-zinc-700 dark:text-zinc-300">Shadow (AI)</span>
      `;
    }
    
    const unpinBtn = document.createElement('button');
    unpinBtn.className = 'text-zinc-400 hover:text-rose-500 dark:hover:text-rose-400 transition-colors p-0.5 rounded cursor-pointer';
    unpinBtn.title = 'Unpin Message';
    unpinBtn.innerHTML = `
      <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <line x1="18" y1="6" x2="6" y2="18"></line>
        <line x1="6" y1="6" x2="18" y2="18"></line>
      </svg>
    `;
    unpinBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      togglePinMessage(id);
    });
    
    cardHeader.appendChild(roleSpan);
    cardHeader.appendChild(unpinBtn);
    
    // Card Text Content
    const cardBody = document.createElement('div');
    cardBody.className = 'text-xs text-zinc-600 dark:text-zinc-300 line-clamp-4 leading-relaxed font-normal whitespace-pre-wrap';
    cardBody.textContent = details.text;
    
    // Card Footer Actions
    const cardFooter = document.createElement('div');
    cardFooter.className = 'flex items-center justify-between mt-1 pt-1.5 border-t border-zinc-50 dark:border-zinc-800/40';
    
    const jumpBtn = document.createElement('button');
    jumpBtn.className = 'text-[10px] text-indigo-600 dark:text-indigo-400 hover:text-indigo-500 font-medium flex items-center gap-1 cursor-pointer';
    jumpBtn.innerHTML = `
      <svg class="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
        <path stroke-linecap="round" stroke-linejoin="round" d="M15 15l-2 5L9 9l11 4-5 2zm0 0l5 5M7.188 2.239l.777 2.897M5.136 7.965l-2.898-.777M13.95 4.05l-2.122 2.122m-5.657 5.656l-2.12 2.122" />
      </svg>
      <span>Jump</span>
    `;
    jumpBtn.addEventListener('click', () => {
      jumpToMessage(id);
    });
    
    const copyContentBtn = document.createElement('button');
    copyContentBtn.className = 'text-[10px] text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 font-medium flex items-center gap-1 cursor-pointer';
    copyContentBtn.innerHTML = `
      <svg class="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
        <path stroke-linecap="round" stroke-linejoin="round" d="M8 5H6a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2v-1M8 5a2 2 0 002 2h2a2 2 0 002-2M8 5a2 2 0 012-2h2a2 2 0 012 2m0 0h2a2 2 0 012 2v3m2 4H10m0 0l3-3m-3 3l3 3" />
      </svg>
      <span class="copy-lbl">Copy</span>
    `;
    copyContentBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(details.text);
        const lbl = copyContentBtn.querySelector('.copy-lbl');
        if (lbl) lbl.textContent = 'Copied!';
        setTimeout(() => {
          if (lbl) lbl.textContent = 'Copy';
        }, 1500);
      } catch (err) {
        console.error('Failed to copy: ', err);
      }
    });
    
    cardFooter.appendChild(jumpBtn);
    cardFooter.appendChild(copyContentBtn);
    
    card.appendChild(cardHeader);
    card.appendChild(cardBody);
    card.appendChild(cardFooter);
    
    pinnedItemsContainer.appendChild(card);
  });
  
  updatePinnedBadge();
}

/**
 * Creates and returns a beautifully styled Reaction button that toggles a floating menu.
 */
function createReactButton(id: string) {
  const container = document.createElement('div');
  container.className = 'relative inline-block leading-none';

  const reactBtn = document.createElement('button');
  reactBtn.className = 'text-zinc-500 dark:text-zinc-400 hover:text-indigo-600 dark:hover:text-indigo-400 transition-all flex items-center gap-1 cursor-pointer focus:outline-none py-0.5 px-1.5 rounded hover:bg-zinc-200 dark:hover:bg-zinc-900';
  reactBtn.title = 'Add Reaction';
  reactBtn.innerHTML = `
    <svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="12" cy="12" r="10"></circle>
      <path d="M8 14s1.5 2 4 2 4-2 4-2"></path>
      <line x1="9" y1="9" x2="9.01" y2="9"></line>
      <line x1="15" y1="9" x2="15.01" y2="9"></line>
    </svg>
  `;

  const popover = document.createElement('div');
  popover.className = 'absolute right-0 bottom-full mb-1.5 z-50 flex items-center gap-1 p-1 bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 rounded-xl shadow-xl hidden animate-fadeIn scale-95 origin-bottom-right transition-all duration-150 reaction-menu-popover';
  popover.addEventListener('click', (e) => e.stopPropagation());

  const emojis = ['👍', '❤️', '😂', '😮', '😢', '🙏'];
  emojis.forEach(emoji => {
    const btn = document.createElement('button');
    btn.className = 'hover:scale-125 hover:rotate-6 active:scale-95 transition-all p-1 text-base cursor-pointer focus:outline-none';
    btn.textContent = emoji;
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      toggleReaction(id, emoji);
      popover.classList.add('hidden');
    });
    popover.appendChild(btn);
  });

  reactBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    // Close other reaction popovers
    document.querySelectorAll('.reaction-menu-popover').forEach((p) => {
      if (p !== popover) p.classList.add('hidden');
    });
    popover.classList.toggle('hidden');
  });

  container.appendChild(reactBtn);
  container.appendChild(popover);

  return container;
}

/**
 * Toggles an emoji reaction on a specific message.
 */
function toggleReaction(id: string, emoji: string) {
  if (!messageReactions[id]) {
    messageReactions[id] = [];
  }

  const index = messageReactions[id].indexOf(emoji);
  if (index > -1) {
    messageReactions[id].splice(index, 1);
  } else {
    messageReactions[id].push(emoji);
  }

  if (messageReactions[id].length === 0) {
    delete messageReactions[id];
  }

  renderReactions(id);
  saveChatSession();
}

/**
 * Renders the emoji reaction pills under a message bubble.
 */
function renderReactions(id: string) {
  const container = document.getElementById(`${id}-reactions`);
  if (!container) return;

  container.innerHTML = '';
  const reactions = messageReactions[id] || [];

  if (reactions.length === 0) {
    container.classList.add('hidden');
    return;
  }

  container.classList.remove('hidden');

  reactions.forEach(emoji => {
    const pill = document.createElement('button');
    pill.className = 'inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs bg-zinc-100 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-850 text-zinc-700 dark:text-zinc-300 font-medium cursor-pointer hover:bg-zinc-200 dark:hover:bg-zinc-800 transition-all focus:outline-none select-none active:scale-95 shadow-sm';
    pill.innerHTML = `<span>${emoji}</span><span class="text-[9px] opacity-70">1</span>`;

    pill.addEventListener('click', (e) => {
      e.stopPropagation();
      toggleReaction(id, emoji);
    });

    container.appendChild(pill);
  });
}

/**
 * Creates and returns a beautifully styled Reply button to start a side-thread.
 */
function createReplyButton(id: string) {
  const replyBtn = document.createElement('button');
  replyBtn.className = 'text-zinc-500 dark:text-zinc-400 hover:text-indigo-600 dark:hover:text-indigo-400 transition-all flex items-center gap-1 cursor-pointer focus:outline-none py-0.5 px-1.5 rounded hover:bg-zinc-200 dark:hover:bg-zinc-900';
  replyBtn.title = 'Reply (Open Side-Thread)';
  replyBtn.innerHTML = `
    <svg class="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
      <path stroke-linecap="round" stroke-linejoin="round" d="M3 10h10a8 8 0 018 8v2M3 10l6 6m-6-6l6-6" />
    </svg>
    <span class="text-[9px] font-normal hidden min-[400px]:inline">Reply</span>
  `;
  replyBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    openThreadSidebar(id);
  });
  return replyBtn;
}

/**
 * Opens the Side-Thread sidebar for a specific message.
 */
function openThreadSidebar(id: string) {
  activeThreadParentId = id;
  
  // Close pinned sidebar to save space
  pinnedSidebar.classList.add('hidden');
  togglePinnedBtn?.classList.remove('bg-zinc-100', 'dark:bg-zinc-900', 'text-indigo-600', 'dark:text-indigo-400');
  
  // Open thread sidebar
  threadSidebar.classList.remove('hidden');
  
  // Update parent context quote
  const parentBody = document.getElementById(`${id}-body`);
  const parentText = parentBody ? (parentBody.dataset.rawMarkdown || parentBody.textContent || '').trim() : '';
  threadParentContext.textContent = parentText ? `"${parentText}"` : 'Discussing message';
  
  // Render replies
  renderThreadReplies(id);
  
  // Focus thread input
  setTimeout(() => threadInput.focus(), 100);
}

/**
 * Closes the Side-Thread sidebar.
 */
function closeThreadSidebar() {
  activeThreadParentId = null;
  threadSidebar.classList.add('hidden');
}

/**
 * Renders the emoji reply indicators/indicators inside chat bubbles.
 */
function renderThreadIndicator(id: string) {
  const container = document.getElementById(`${id}-thread-indicator`);
  if (!container) return;
  
  const replies = sideThreads[id] || [];
  if (replies.length === 0) {
    container.classList.add('hidden');
    container.innerHTML = '';
    return;
  }
  
  container.classList.remove('hidden');
  container.innerHTML = '';
  
  const pill = document.createElement('button');
  pill.className = 'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[10px] bg-indigo-50 hover:bg-indigo-100 dark:bg-indigo-950/30 dark:hover:bg-indigo-950/50 border border-indigo-100 dark:border-indigo-900/30 text-indigo-600 dark:text-indigo-400 font-semibold cursor-pointer transition-all focus:outline-none select-none active:scale-95 shadow-sm';
  pill.innerHTML = `
    <svg class="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2.5">
      <path stroke-linecap="round" stroke-linejoin="round" d="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z" />
    </svg>
    <span>${replies.length} ${replies.length === 1 ? 'Reply' : 'Replies'}</span>
  `;
  
  pill.addEventListener('click', (e) => {
    e.stopPropagation();
    openThreadSidebar(id);
  });
  
  container.appendChild(pill);
}

/**
 * Renders the replies inside the sidebar for the active parent message.
 */
async function renderThreadReplies(parentId: string) {
  if (!threadRepliesContainer) return;
  threadRepliesContainer.innerHTML = '';
  
  const replies = sideThreads[parentId] || [];
  
  if (replies.length === 0) {
    threadRepliesContainer.innerHTML = `
      <div class="flex flex-col items-center justify-center text-center py-16 px-4 space-y-3">
        <div class="w-12 h-12 rounded-xl bg-zinc-100 dark:bg-zinc-900/60 border border-zinc-200 dark:border-zinc-800 flex items-center justify-center text-zinc-400 dark:text-zinc-500">
          <svg class="w-5 h-5 text-indigo-500" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.5">
            <path stroke-linecap="round" stroke-linejoin="round" d="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z" />
          </svg>
        </div>
        <div class="space-y-1">
          <p class="text-xs font-semibold text-zinc-700 dark:text-zinc-300">Start side-thread discussion</p>
          <p class="text-[10px] text-zinc-500 dark:text-zinc-400 leading-normal max-w-[180px] mx-auto">
            Discuss specific aspects or details of this message contextually with Shadow.
          </p>
        </div>
      </div>
    `;
    return;
  }
  
  for (const reply of replies) {
    const bubble = document.createElement('div');
    bubble.className = `flex flex-col space-y-1 max-w-[85%] ${reply.role === 'user' ? 'ml-auto items-end' : 'mr-auto items-start'}`;
    
    // Label
    const meta = document.createElement('div');
    meta.className = 'text-[9px] text-zinc-400 dark:text-zinc-500 px-1 font-medium';
    meta.textContent = reply.role === 'user' ? 'You' : 'Shadow';
    
    // Body
    const body = document.createElement('div');
    body.className = `px-3 py-2 text-xs rounded-xl leading-relaxed ${
      reply.role === 'user'
        ? 'bg-indigo-600 text-white rounded-tr-none border border-indigo-500/20'
        : 'bg-zinc-100 dark:bg-zinc-900 text-zinc-800 dark:text-zinc-200 rounded-tl-none border border-zinc-200 dark:border-zinc-800 prose-chat'
    }`;
    
    const parsed = await marked.parse(reply.text);
    body.innerHTML = parsed;
    
    bubble.appendChild(meta);
    bubble.appendChild(body);
    threadRepliesContainer.appendChild(bubble);
  }
  
  // Scroll replies container to bottom
  threadRepliesContainer.scrollTo({
    top: threadRepliesContainer.scrollHeight,
    behavior: 'smooth'
  });
}

/**
 * Sends a message inside the side-thread discussion to Gemini and displays response.
 */
async function handleSendThreadReply() {
  const parentId = activeThreadParentId;
  if (!parentId) return;
  
  const text = threadInput.value.trim();
  if (!text || isThreadGenerating) return;
  
  threadInput.value = '';
  threadSendBtn.disabled = true;
  
  if (!sideThreads[parentId]) {
    sideThreads[parentId] = [];
  }
  
  // 1. Add user reply
  const userReply: ThreadReply = {
    id: `reply-user-${Date.now()}`,
    role: 'user',
    text: text,
    timestamp: Date.now()
  };
  
  sideThreads[parentId].push(userReply);
  await renderThreadReplies(parentId);
  renderThreadIndicator(parentId);
  saveChatSession();
  
  // 2. Add AI reply
  isThreadGenerating = true;
  threadTypingIndicator.classList.remove('hidden');
  threadRepliesContainer.scrollTo({
    top: threadRepliesContainer.scrollHeight,
    behavior: 'smooth'
  });
  
  // Prepare parent message context
  const parentBody = document.getElementById(`${parentId}-body`);
  const parentText = parentBody ? (parentBody.dataset.rawMarkdown || parentBody.textContent || '').trim() : '';
  
  // Format history
  let threadHistoryText = '';
  sideThreads[parentId].forEach((reply) => {
    const roleName = reply.role === 'user' ? 'User' : 'Shadow';
    threadHistoryText += `${roleName}: ${reply.text}\n\n`;
  });
  
  try {
    if (!ai) {
      initGemini();
    }
    
    const response = await ai.models.generateContent({
      model: activeModel,
      contents: `You are discussing a specific point from the main conversation in a focused side-thread.
  
Original message being discussed (Parent Message):
"${parentText}"

Here is the side-thread conversation history so far:
${threadHistoryText}

Please respond to the latest message in the side-thread as Shadow Chat, keeping with your active personality: "${PERSONAS[activePersona]}".
Respond directly to the side-thread point. Keep your reply focused, clean, elegant, and formatted in Markdown. Do not include any prefix like "Shadow:" or "AI:" in your response.`,
      config: {
        systemInstruction: PERSONAS[activePersona],
      }
    });
    
    const replyText = response.text || 'I could not generate a response for this side-thread.';
    
    const modelReply: ThreadReply = {
      id: `reply-model-${Date.now()}`,
      role: 'model',
      text: replyText,
      timestamp: Date.now()
    };
    
    sideThreads[parentId].push(modelReply);
    await renderThreadReplies(parentId);
    renderThreadIndicator(parentId);
    saveChatSession();
  } catch (error) {
    console.error("Failed to generate side-thread reply:", error);
    const errorReply: ThreadReply = {
      id: `reply-model-err-${Date.now()}`,
      role: 'model',
      text: `⚠️ **Error generating response:** ${error instanceof Error ? error.message : String(error)}`,
      timestamp: Date.now()
    };
    sideThreads[parentId].push(errorReply);
    await renderThreadReplies(parentId);
  } finally {
    isThreadGenerating = false;
    threadTypingIndicator.classList.add('hidden');
    threadInput.disabled = false;
    threadInput.focus();
    threadSendBtn.disabled = threadInput.value.trim().length === 0;
  }
}

/**
 * Configures the application's color theme automatically based on the user's OS system preferences.
 */
function initTheme() {
  const updateTheme = () => {
    if (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches) {
      document.documentElement.classList.add('dark');
    } else {
      document.documentElement.classList.remove('dark');
    }
  };

  // Run immediately on startup
  updateTheme();

  // Set up listener for OS preference changes
  if (window.matchMedia) {
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', updateTheme);
  }
}

/**
 * System Entrypoint.
 */
function main() {
  // Setup applet credentials and initial settings
  initTheme();
  restoreChatSession();
  setupEventListeners();
  updateExportButtonState();
  checkSpeechSupport();
  chatInput.focus();
}

// Kickoff
main();
